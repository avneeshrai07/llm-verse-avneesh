from __future__ import annotations

import pytest

import llm_verse_avneesh  # noqa: F401  -- triggers provider registration
from llm_verse_avneesh import models
from llm_verse_avneesh.registry import get_handler, is_registered, list_providers
from llm_verse_avneesh.exceptions import ProviderNotFoundError


EXPECTED_PROVIDERS = {
    "claude-sonnet-5-5",
    "claude-opus-5-5",
    "claude-haiku-5-5",
    "claude-haiku-4-5",
    "nova-lite",
    "nova-2-lite",
    "nova-2-lite-grounding",
    "nova-pro",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gpt-oss-120b",
    "gpt-oss-20b",
    "qwen-3.6-27b",
}


def test_all_expected_providers_registered():
    registered = set(list_providers())
    assert EXPECTED_PROVIDERS.issubset(registered)


def test_is_registered_true_for_known_provider():
    assert is_registered("nova-lite")


def test_is_registered_false_for_unknown_provider():
    assert not is_registered("does-not-exist")


def test_get_handler_raises_for_unknown_provider():
    with pytest.raises(ProviderNotFoundError):
        get_handler("does-not-exist")


def test_get_handler_returns_callable_for_known_provider():
    handler = get_handler("nova-lite")
    assert callable(handler)


def test_dead_temp_provider_removed():
    # amazon_nova2_lite_temp was a dead experimental duplicate of nova-2-lite
    # in the original repo; it should not exist under any name here.
    assert "amazon_nova2_lite_temp" not in list_providers()


def test_models_py_lists_every_registered_non_bedrock_model():
    # A model missing from these sets would be asked for AWS credentials.
    listed = {
        "gemini": models.GEMINI_MODEL_NAMES,
        "groq": models.GROQ_MODEL_NAMES,
        "anthropic": models.ANTHROPIC_MODEL_NAMES,
    }
    for provider, names in listed.items():
        registered = {
            entry["llm_name"] for entry in llm_verse_avneesh.list_models()
            if entry["provider"] == provider
        }
        assert registered == set(names)
