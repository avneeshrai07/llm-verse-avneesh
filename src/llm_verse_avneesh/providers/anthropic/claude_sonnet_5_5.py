from __future__ import annotations
import logging
from langchain_anthropic import ChatAnthropic
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage

from ..._register import register
from ...models import LLMRequest
from ...types import LLMResponse

logger = logging.getLogger(__name__)
MODEL_ID = "claude-sonnet-5-5"
DISPLAY_NAME = "Claude Sonnet 5.5"
SUPPORTS_STRUCTURED_OUTPUT = True
SUPPORTS_TOOLS = True
SUPPORTS_EFFORT = True
# Anthropic keeps what was sent for a while; reading it back costs a fraction of sending it again. Each read restarts
# the clock. The tools and system prompt are kept an hour, as questions are often minutes apart; a question's own
# steps follow within seconds, so 5 minutes, which is cheaper to store, is enough for them.
STABLE_CACHE = {"type": "ephemeral", "ttl": "1h"}
CACHE = {"type": "ephemeral"}
NOTES = (
    "Called on the Anthropic API, not Bedrock. temperature is accepted but ignored: "
    "Sonnet 5.5 rejects non-default sampling values. max_tokens includes the model's "
    "thinking. If Claude declines a request, the API retries it on a fallback model, "
    "while the response's `model` still says claude-sonnet-5-5. With tools, prompt caching is on."
)


def _text_of(content) -> str:
    """Claude returns a list of blocks (thinking, text, tool_use); keep only the text."""
    if isinstance(content, str):
        return content
    return "".join(
        block.get("text", "") for block in content
        if isinstance(block, dict) and block.get("type") == "text"
    )


def _check_stop(response) -> None:
    """A refused or cut-off reply must not be returned as if it were complete."""
    stop_reason = response.response_metadata.get("stop_reason")
    if stop_reason == "refusal":
        raise ValueError(f"{MODEL_ID} refused the request.")
    if stop_reason == "max_tokens":
        raise ValueError(f"{MODEL_ID} hit max_tokens before finishing; raise max_tokens.")


@register("claude-sonnet-5-5")
async def claude_sonnet_5_5_function(request: LLMRequest) -> dict:
    """Anthropic Claude Sonnet 5.5. Plain text or structured (pydantic_model) output; pass tools=[...] to run an agentic tool-calling loop."""

    client = ChatAnthropic(
        model=MODEL_ID,
        api_key=request.anthropic_api_key.get_secret_value(),
        max_tokens=request.max_tokens,
        effort=request.effort,                    # low | medium | high | xhigh | max, or None
        betas=["server-side-fallback-2026-07-01"],
        model_kwargs={"fallbacks": "default"},
    )

    user_message = (
        f"{request.user_prompt}\n\nContext:\n{request.context}"
        if request.context else request.user_prompt
    )
    # In a tool loop everything is sent again at each step, so it is cached: this mark covers the tools and the system
    # prompt, the same for every question. Without tools there is one call and nothing would read the cache.
    system = request.system_prompt
    if request.tools and system:
        system = [{"type": "text", "text": system, "cache_control": STABLE_CACHE}]
    messages = [
        SystemMessage(content=system),
        HumanMessage(content=user_message),
    ]

    # ── Structured output (pydantic schema provided) ──────────
    if request.pydantic_model is not None:
        structured_client = client.with_structured_output(
            request.pydantic_model,
            method="json_schema",   # the default forces a tool call, which Sonnet 5.5 rejects
            include_raw=True,
        )
        response = await structured_client.ainvoke(messages)
        raw, parsed = response["raw"], response["parsed"]
        usage = raw.usage_metadata or {}
        _check_stop(raw)

        if parsed is None:
            raise ValueError(
                f"{MODEL_ID} returned a response that could not be parsed into "
                f"{request.pydantic_model.__name__}: {response.get('parsing_error')}\n"
                f"Raw response: {_text_of(raw.content)[:500]}"
            )

        logger.info(
            "%s [structured] | identifier=%s | input=%d | output=%d",
            MODEL_ID, request.llm_identifier,
            usage.get("input_tokens", 0), usage.get("output_tokens", 0),
        )
        return LLMResponse(
            response=parsed.model_dump(),
            provider="anthropic",
            model=MODEL_ID,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            llm_identifier=request.llm_identifier,
        ).model_dump()

    # ── Plain text, or an agentic tool-calling loop when tools are given ──
    tools_by_name = {getattr(tool, "name", None): tool for tool in request.tools or []}
    if request.tools:
        client = client.bind_tools(request.tools)

    max_iterations = request.max_iterations if request.max_iterations is not None else 10
    total_input_tokens = 0
    total_output_tokens = 0
    cache_read_tokens = 0
    cache_write_tokens = 0
    final_response = None
    # a second mark, moved by the API to the end of each request: what this loop has added so far
    call_options = {"cache_control": CACHE} if request.tools else {}

    for iteration in range(max_iterations):
        response = await client.ainvoke(messages, **call_options)
        usage = response.usage_metadata or {}
        total_input_tokens += usage.get("input_tokens", 0)
        total_output_tokens += usage.get("output_tokens", 0)
        # part of input_tokens: read from the cache, or written to it (under either name)
        details = usage.get("input_token_details") or {}
        cache_read_tokens += details.get("cache_read") or 0
        cache_write_tokens += sum(
            details.get(key) or 0
            for key in ("cache_creation", "ephemeral_5m_input_tokens", "ephemeral_1h_input_tokens")
        )
        _check_stop(response)
        # Append the whole reply unchanged: its thinking blocks must go back with it.
        messages.append(response)
        final_response = response

        if response.response_metadata.get("stop_reason") == "pause_turn":
            continue
        if not response.tool_calls:
            break

        logger.info(
            "%s | identifier=%s | iteration=%d/%d | %d tool call(s): %s",
            MODEL_ID, request.llm_identifier, iteration + 1, max_iterations,
            len(response.tool_calls), [tc["name"] for tc in response.tool_calls],
        )

        for tool_call in response.tool_calls:
            tool_name = tool_call["name"]
            tool = tools_by_name.get(tool_name)
            status = "success"
            try:
                if tool is None:
                    raise LookupError(f"Tool '{tool_name}' not found")
                tool_result = await tool.ainvoke(tool_call["args"])
            except Exception as exc:
                logger.error("%s | tool error | %s | %s", MODEL_ID, tool_name, exc)
                tool_result = f"Error executing tool '{tool_name}': {exc}"
                status = "error"

            messages.append(ToolMessage(
                content=str(tool_result), tool_call_id=tool_call["id"], status=status,
            ))
    else:
        raise RuntimeError(f"{MODEL_ID} did not finish within {max_iterations} iterations.")

    logger.info(
        "%s [text] | identifier=%s | input=%d (cache read=%d, written=%d) | output=%d",
        MODEL_ID, request.llm_identifier, total_input_tokens, cache_read_tokens, cache_write_tokens,
        total_output_tokens,
    )
    return LLMResponse(
        response=_text_of(final_response.content),
        provider="anthropic",
        model=MODEL_ID,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        llm_identifier=request.llm_identifier,
    ).model_dump()
