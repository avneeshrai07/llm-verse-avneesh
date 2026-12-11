"""Gemini handlers against a faked Google API: the real LangChain client runs, nothing goes over the network."""

from __future__ import annotations

import pytest

pytest.importorskip("langchain_google_genai")

from google.genai import types
from google.genai.caches import Caches
from google.genai.models import AsyncModels
from langchain_core.tools import tool
from pydantic import BaseModel

from llm_verse_avneesh import LLMCallError, Router
from llm_verse_avneesh.providers.gemini import (
    gemini_3_1_flash_lite,
    gemini_3_5_flash_lite,
    gemini_3_8_flash,
)

ALL_MODELS = [
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
]

# The models with explicit caching; each file keeps its own.
CACHING_MODULES = [gemini_3_1_flash_lite, gemini_3_5_flash_lite, gemini_3_8_flash]


@tool
def add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _reply(part: types.Part, finish: str = "STOP") -> types.GenerateContentResponse:
    return types.GenerateContentResponse(
        candidates=[types.Candidate(
            content=types.Content(role="model", parts=[part]), finish_reason=finish,
        )],
        usage_metadata=types.GenerateContentResponseUsageMetadata(
            prompt_token_count=100, candidates_token_count=10,
            cached_content_token_count=80, total_token_count=110,
        ),
    )


TOOL_CALL = types.Part(
    function_call=types.FunctionCall(id="call-1", name="add", args={"a": 2, "b": 3}),
    thought_signature=b"signature",
)
ANSWER = types.Part(text="5")


@pytest.fixture
def api(monkeypatch):
    """Fake generate_content and caches.create, recording what was sent."""

    class Api:
        replies: list = []
        requests: list = []
        caches: list = []
        cache_error: Exception | None = None

    state = Api()
    state.replies, state.requests, state.caches = [], [], []

    async def generate_content(self, *, model, contents, config):
        state.requests.append({"model": model, "contents": list(contents), "config": config})
        return state.replies.pop(0)

    def create_cache(self, *, model, config):
        state.caches.append({"model": model, "config": config})
        if state.cache_error:
            raise state.cache_error
        return types.CachedContent(name=f"cachedContents/{len(state.caches)}")

    monkeypatch.setattr(AsyncModels, "generate_content", generate_content)
    monkeypatch.setattr(Caches, "create", create_cache)
    for module in CACHING_MODULES:
        module._caches.clear()
    yield state
    for module in CACHING_MODULES:
        module._caches.clear()


async def _ask(model: str, **extra):
    arguments = dict(
        llm_name=model, system_prompt="You add numbers.", user_prompt="2 + 3?",
        context=None, temperature=0.5, pydantic_model=None, max_tokens=500,
        repo_name="repo", llm_identifier="id", google_api_key="fake-key",
    )
    arguments.update(extra)
    return await Router().get_response(**arguments)


@pytest.mark.parametrize("model", ALL_MODELS)
async def test_plain_text_calls_the_named_model_without_explicit_cache(api, model):
    api.replies = [_reply(ANSWER)]

    result = await _ask(model)

    assert result["response"] == "5"
    assert result["model"] == model
    assert api.requests[0]["model"] == model
    assert api.caches == []


@pytest.mark.parametrize("model", ALL_MODELS)
async def test_temperature_sent_only_where_the_model_accepts_it(api, model):
    api.replies = [_reply(ANSWER)]

    await _ask(model)

    expected = 0.5 if model == "gemini-3.1-flash-lite" else None
    assert api.requests[0]["config"].temperature == expected


@pytest.mark.parametrize("model", ALL_MODELS[:3])
async def test_tool_loop_uses_one_cache_across_calls(api, model):
    api.replies = [_reply(TOOL_CALL), _reply(ANSWER), _reply(ANSWER)]

    first = await _ask(model, tools=[add])
    await _ask(model, tools=[add], user_prompt="and again?")

    assert first["response"] == "5"
    assert first["input_tokens"] == 200
    assert len(api.caches) == 1
    assert api.caches[0]["config"].ttl == "3600s"
    for request in api.requests:
        assert request["config"].cached_content == "cachedContents/1"
        assert request["config"].tools is None
        assert request["config"].system_instruction is None


async def test_different_system_prompt_gets_its_own_cache(api):
    api.replies = [_reply(ANSWER), _reply(ANSWER)]

    await _ask("gemini-3.8-flash", tools=[add])
    await _ask("gemini-3.8-flash", tools=[add], system_prompt="Another prompt.")

    assert len(api.caches) == 2


async def test_expired_cache_is_recreated(api):
    api.replies = [_reply(ANSWER), _reply(ANSWER)]

    await _ask("gemini-3.8-flash", tools=[add])
    caches = gemini_3_8_flash._caches
    for key, (name, _) in list(caches.items()):
        caches[key] = (name, 0.0)
    await _ask("gemini-3.8-flash", tools=[add])

    assert len(api.caches) == 2
    assert api.requests[1]["config"].cached_content == "cachedContents/2"


async def test_call_goes_through_when_the_cache_cannot_be_created(api):
    api.cache_error = RuntimeError("cached content is too small")
    api.replies = [_reply(TOOL_CALL), _reply(ANSWER), _reply(ANSWER)]

    result = await _ask("gemini-3.8-flash", tools=[add])
    await _ask("gemini-3.8-flash", tools=[add])

    assert result["response"] == "5"
    assert len(api.caches) == 1  # the failure is remembered, not retried at once
    for request in api.requests:
        assert request["config"].cached_content is None
        assert request["config"].tools
        assert request["config"].system_instruction


async def test_hydrogen_never_creates_an_explicit_cache(api):
    api.replies = [_reply(TOOL_CALL), _reply(ANSWER)]

    await _ask("gemini-4-hydrogen", tools=[add])

    assert api.caches == []
    assert api.requests[0]["config"].tools


async def test_tool_result_and_thought_signature_are_sent_back(api):
    api.replies = [_reply(TOOL_CALL), _reply(ANSWER)]

    await _ask("gemini-4-hydrogen", tools=[add])

    _, model_turn, tool_turn = api.requests[1]["contents"]
    assert model_turn.parts[0].thought_signature == b"signature"
    assert tool_turn.parts[0].function_response.name == "add"
    assert "5" in str(tool_turn.parts[0].function_response.response)


async def test_structured_output(api):
    class Sum(BaseModel):
        total: int

    api.replies = [_reply(types.Part(text='{"total": 5}'))]

    result = await _ask("gemini-3.8-flash", pydantic_model=Sum)

    assert result["response"] == {"total": 5}


async def test_cut_off_reply_is_an_error(api):
    api.replies = [_reply(ANSWER, finish="MAX_TOKENS")]

    with pytest.raises(LLMCallError, match="max_tokens"):
        await _ask("gemini-3.8-flash")


async def test_running_out_of_iterations_is_an_error(api):
    api.replies = [_reply(TOOL_CALL)]

    with pytest.raises(LLMCallError, match="did not finish"):
        await _ask("gemini-4-hydrogen", tools=[add], max_iterations=1)
