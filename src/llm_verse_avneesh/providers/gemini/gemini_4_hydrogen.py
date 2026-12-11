from __future__ import annotations

import logging

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_google_genai import ChatGoogleGenerativeAI

from ..._register import register
from ...models import LLMRequest
from ...types import LLMResponse

logger = logging.getLogger(__name__)
MODEL_ID = "gemini-4-hydrogen"
DISPLAY_NAME = "Gemini 4 Hydrogen"
SUPPORTS_STRUCTURED_OUTPUT = True
SUPPORTS_TOOLS = True
NOTES = (
    "No built-in web-search/grounding tool is wired up; only user-supplied tools=[...]. temperature is accepted but ignored: this model uses fixed sampling. max_tokens includes the model's thinking. Caching is Google's automatic (implicit) kind only; this model has no explicit caching."
)
# Caching is automatic on Google's side: a request that begins like a recent one is
# billed less. This model has no explicit caching, so there is nothing to set up.


def _text_of(content) -> str:
    """Gemini 3+ returns a list of blocks; keep only the text."""
    if isinstance(content, str):
        return content
    return "".join(
        block if isinstance(block, str) else block.get("text", "")
        for block in content
        if isinstance(block, str) or block.get("type") == "text"
    )


def _check_finish(response) -> None:
    """A blocked or cut-off reply must not be returned as if it were complete."""
    reason = response.response_metadata.get("finish_reason")
    if reason == "MAX_TOKENS":
        raise ValueError(f"{MODEL_ID} hit max_tokens before finishing; raise max_tokens.")
    if reason not in (None, "STOP"):
        raise ValueError(f"{MODEL_ID} stopped without a complete answer: {reason}")


def _cache_read(usage: dict) -> int:
    return (usage.get("input_token_details") or {}).get("cache_read") or 0


@register("gemini-4-hydrogen")
async def gemini_4_hydrogen_function(request: LLMRequest) -> dict:
    """Google Gemini 4 Hydrogen. Plain text or structured (pydantic_model) output; pass tools=[...] to run an agentic tool-calling loop."""
    options = {
        "model": MODEL_ID,
        "google_api_key": request.google_api_key.get_secret_value(),
        "max_tokens": request.max_tokens,
    }
    client = ChatGoogleGenerativeAI(**options)

    user_message = (
        f"{request.user_prompt}\n\nContext:\n{request.context}"
        if request.context else request.user_prompt
    )
    system_message = SystemMessage(content=request.system_prompt)
    user = HumanMessage(content=user_message)

    # ── Structured output (pydantic schema provided) ──────────
    if request.pydantic_model is not None:
        structured_client = client.with_structured_output(
            request.pydantic_model, method="json_schema", include_raw=True,
        )
        response = await structured_client.ainvoke([system_message, user])
        raw, parsed = response["raw"], response["parsed"]
        usage = raw.usage_metadata or {}
        _check_finish(raw)

        if parsed is None:
            raise ValueError(
                f"{MODEL_ID} returned a response that could not be parsed into "
                f"{request.pydantic_model.__name__}: {response.get('parsing_error')}\n"
                f"Raw response: {_text_of(raw.content)[:500]}"
            )

        logger.info(
            "%s [structured] | identifier=%s | input=%d (cache read=%d) | output=%d",
            MODEL_ID, request.llm_identifier, usage.get("input_tokens", 0), _cache_read(usage),
            usage.get("output_tokens", 0),
        )
        return LLMResponse(
            response=parsed.model_dump(),
            provider="google",
            model=MODEL_ID,
            input_tokens=usage.get("input_tokens", 0),
            output_tokens=usage.get("output_tokens", 0),
            llm_identifier=request.llm_identifier,
        ).model_dump()

    # ── Plain text, or an agentic tool-calling loop when tools are given ──
    tools_by_name = {getattr(tool, "name", None): tool for tool in request.tools or []}
    messages = [system_message, user]
    if request.tools:
        client = client.bind_tools(request.tools)

    max_iterations = request.max_iterations if request.max_iterations is not None else 10
    total_input_tokens = 0
    total_output_tokens = 0
    cache_read_tokens = 0

    for iteration in range(max_iterations):
        response = await client.ainvoke(messages)
        usage = response.usage_metadata or {}
        total_input_tokens += usage.get("input_tokens", 0)
        total_output_tokens += usage.get("output_tokens", 0)
        cache_read_tokens += _cache_read(usage)
        _check_finish(response)
        # Append the whole reply unchanged: its thought signatures must go back with it.
        messages.append(response)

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
                content=str(tool_result), tool_call_id=tool_call["id"],
                name=tool_name, status=status,
            ))
    else:
        raise RuntimeError(f"{MODEL_ID} did not finish within {max_iterations} iterations.")

    logger.info(
        "%s [text] | identifier=%s | input=%d (cache read=%d) | output=%d",
        MODEL_ID, request.llm_identifier, total_input_tokens, cache_read_tokens, total_output_tokens,
    )
    return LLMResponse(
        response=_text_of(response.content),
        provider="google",
        model=MODEL_ID,
        input_tokens=total_input_tokens,
        output_tokens=total_output_tokens,
        llm_identifier=request.llm_identifier,
    ).model_dump()
