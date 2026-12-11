"""Anthropic handlers with the API call faked: the real LangChain client builds each request, nothing is sent."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

pytest.importorskip("langchain_anthropic")

from anthropic.types.beta import BetaMessage
from anthropic.types import Message
from langchain_anthropic import ChatAnthropic
from pydantic import BaseModel

import llm_verse_avneesh
from llm_verse_avneesh import Router, RouterValidationError

MODELS = ["claude-opus-5-5", "claude-sonnet-5-5", "claude-haiku-5-5"]


@pytest.fixture
def api(monkeypatch):
    """Record each request payload and answer with `api.text`."""

    class Api:
        text = "hello"

        def __init__(self):
            self.payloads = []

    state = Api()

    async def create(self, payload):
        state.payloads.append(payload)
        kind = BetaMessage if "betas" in payload else Message
        message = kind.model_validate({
            "id": "msg_1", "type": "message", "role": "assistant", "model": payload["model"],
            "content": [{"type": "text", "text": state.text}],
            "stop_reason": "end_turn", "stop_sequence": None,
            "usage": {"input_tokens": 10, "output_tokens": 2},
        })
        # the library asks for the raw HTTP response and parses it itself
        return SimpleNamespace(parse=lambda: message, headers={})

    monkeypatch.setattr(ChatAnthropic, "_acreate", create)
    return state


async def _ask(model: str, **extra):
    arguments = dict(
        llm_name=model, system_prompt="Be brief.", user_prompt="Hi", context=None,
        temperature=0.5, pydantic_model=None, max_tokens=500,
        repo_name="repo", llm_identifier="id", anthropic_api_key="fake-key",
    )
    arguments.update(extra)
    return await Router().get_response(**arguments)


@pytest.mark.parametrize("model", MODELS)
@pytest.mark.parametrize("effort", ["low", "medium", "high", "xhigh", "max"])
async def test_the_callers_effort_is_sent(api, model, effort):
    result = await _ask(model, effort=effort)

    assert result["response"] == "hello"
    assert api.payloads[0]["model"] == model
    assert api.payloads[0]["output_config"]["effort"] == effort


@pytest.mark.parametrize("model", MODELS)
async def test_no_effort_is_sent_unless_asked_for(api, model):
    await _ask(model)

    assert "effort" not in api.payloads[0].get("output_config", {})
    assert "temperature" not in api.payloads[0]


async def test_unknown_effort_is_rejected(api):
    with pytest.raises(RouterValidationError, match="effort"):
        await _ask("claude-opus-5-5", effort="extreme")

    assert api.payloads == []


@pytest.mark.parametrize("model", MODELS)
async def test_fallback_is_requested_except_on_haiku(api, model):
    await _ask(model)

    assert ("fallbacks" in api.payloads[0]) == (model != "claude-haiku-5-5")


@pytest.mark.parametrize("model", MODELS)
async def test_structured_output_keeps_the_effort(api, model):
    class Greeting(BaseModel):
        word: str

    api.text = '{"word": "hello"}'

    result = await _ask(model, pydantic_model=Greeting, effort="low")

    assert result["response"] == {"word": "hello"}
    assert api.payloads[0]["output_config"]["effort"] == "low"
    assert api.payloads[0]["output_config"]["format"]["type"] == "json_schema"


@pytest.mark.parametrize("model", MODELS)
def test_model_info_lists_effort(model):
    assert "effort" in llm_verse_avneesh.model_info(model)["optional"]
