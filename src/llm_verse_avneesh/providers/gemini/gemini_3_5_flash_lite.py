from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import time

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langchain_core.utils.function_calling import convert_to_openai_tool
from langchain_google_genai import ChatGoogleGenerativeAI, create_context_cache

from ..._register import register
from ...models import LLMRequest
from ...types import LLMResponse

logger = logging.getLogger(__name__)
MODEL_ID = "gemini-3.5-flash-lite"
DISPLAY_NAME = "Gemini 3.5 Flash Lite"
SUPPORTS_STRUCTURED_OUTPUT = True
SUPPORTS_TOOLS = True
NOTES = (
    "No built-in web-search/grounding tool is wired up; only user-supplied tools=[...]. temperature is accepted but ignored: this model uses fixed sampling. max_tokens includes the model's thinking. With tools, the system prompt and tool declarations are cached for an hour (storage is billed) when large enough to cache."
)
# With tools, the system prompt and tool declarations are stored on Google's side and
# referred to by name, so every question reuses them. Storage is billed per hour.
CACHE_TTL_SECONDS = 3600
# A cache this close to expiring is replaced, so it can't vanish in the middle of a tool loop.
CACHE_RENEW_SECONDS = 300
# After a failed attempt (usually: too few tokens to be cacheable), wait this long before trying again.
CACHE_RETRY_SECONDS = 300

# key -> (cache name, or None if creating it failed; time until which this entry is used)
_caches: dict[str, tuple[str | None, float]] = {}


def _cache_key(request: LLMRequest) -> str:
    """Same account, model, system prompt and tools -> same cache."""
    parts = [
        request.google_api_key.get_secret_value(),
        MODEL_ID,
        request.system_prompt,
        [convert_to_openai_tool(tool) for tool in request.tools],
    ]
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


async def _get_cache(client: ChatGoogleGenerativeAI, request: LLMRequest) -> str | None:
    """Name of a cache holding the system prompt and tools, or None to send them as usual."""
    key = _cache_key(request)
    now = time.monotonic()
    if key in _caches and now < _caches[key][1]:
        return _caches[key][0]

    try:
        name = await asyncio.to_thread(
            create_context_cache,
            client,
            [SystemMessage(content=request.system_prompt)],
            tools=request.tools,
            ttl=f"{CACHE_TTL_SECONDS}s",
        )
    except Exception as exc:
        # Caching only saves money; the request must still go through without it.
        logger.info("%s | identifier=%s | not cached: %s", MODEL_ID, request.llm_identifier, exc)
        _caches[key] = (None, now + CACHE_RETRY_SECONDS)
        return None

    _caches[key] = (name, now + CACHE_TTL_SECONDS - CACHE_RENEW_SECONDS)
    return name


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


@register("gemini-3.5-flash-lite")
async def gemini_3_5_flash_lite_function(request: LLMRequest) -> dict:
    """Google Gemini 3.5 Flash Lite. Plain text or structured (pydantic_model) output; pass tools=[...] to run an agentic tool-calling loop."""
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
        cache_name = await _get_cache(client, request)
        if cache_name:
            # The system prompt and tools are in the cache; Gemini rejects them if sent again.
            client = ChatGoogleGenerativeAI(**options, cached_content=cache_name)
            messages = [user]
        else:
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
