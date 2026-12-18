"""Tests for the token counter."""

from types import SimpleNamespace
from typing import get_args

import tiktoken
import tiktoken.registry
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from esdc.chat import token_counter
from esdc.chat.token_counter import (
    TokenCountSource,
    TokenUsage,
    estimate_messages_tokens,
    estimate_text_tokens,
    extract_usage_from_message,
)


def test_openai_text_uses_tiktoken_when_available(monkeypatch):
    # A real byte-level tokenizer, also available on offline CI workers.
    encoding = tiktoken.Encoding(
        "fixture",
        pat_str=r".+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    monkeypatch.setitem(tiktoken.registry.ENCODINGS, "o200k_base", encoding)
    token_counter._get_tiktoken_encoding.cache_clear()
    text = "2 + 2 = 4. " * 50

    try:
        count = estimate_text_tokens(text, provider_type="openai", model="gpt-4o")
    finally:
        token_counter._get_tiktoken_encoding.cache_clear()

    assert count == len(encoding.encode_ordinary(text))
    assert count > len(text) // 4


def test_preflight_never_downloads_missing_or_corrupt_vocabularies(
    tmp_path, monkeypatch
):
    import hashlib

    def unexpected_download(*args, **kwargs):
        raise AssertionError("preflight must work offline")

    monkeypatch.setenv("TIKTOKEN_CACHE_DIR", str(tmp_path))
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setattr("requests.get", unexpected_download)
    url = "https://openaipublic.blob.core.windows.net/encodings/o200k_base.tiktoken"
    path = tmp_path / hashlib.sha1(url.encode(), usedforsecurity=False).hexdigest()
    path.write_bytes(b"corrupt")
    token_counter._get_tiktoken_encoding.cache_clear()
    try:
        for model in ("gpt-4o", "gpt-4", "future-gpt-model"):
            assert estimate_text_tokens("x" * 80, "openai", model) == 20
        assert path.read_bytes() == b"corrupt"
    finally:
        token_counter._get_tiktoken_encoding.cache_clear()


def test_openai_unknown_model_falls_back_to_base_encoding(monkeypatch):
    encoding = tiktoken.Encoding(
        "fixture",
        pat_str=r".+",
        mergeable_ranks={bytes([i]): i for i in range(256)},
        special_tokens={},
    )
    monkeypatch.setattr(tiktoken.registry, "ENCODINGS", {})
    monkeypatch.setattr(token_counter, "_cached_vocabulary", lambda _: True)
    lookups = []

    def load(name):
        lookups.append(name)
        if name == "o200k_base":
            raise LookupError(name)
        return encoding

    monkeypatch.setattr(tiktoken, "get_encoding", load)
    text = "hello world"
    token_counter._get_tiktoken_encoding.cache_clear()
    try:
        count = estimate_text_tokens(
            text, provider_type="openai", model="future-gpt-model"
        )
        assert count == len(encoding.encode_ordinary(text))
        assert lookups == ["o200k_base", "cl100k_base"]
    finally:
        token_counter._get_tiktoken_encoding.cache_clear()


def test_non_openai_provider_uses_heuristic():
    text = "x" * 80

    count = estimate_text_tokens(text, provider_type="anthropic", model="claude")

    assert count == 20


def test_openai_compatible_non_gpt_uses_heuristic():
    text = "x" * 80

    count = estimate_text_tokens(
        text, provider_type="openai_compatible", model="qwen3:latest"
    )

    assert count == 20


def test_message_counting_includes_system_tool_and_tool_call_args():
    messages = [
        HumanMessage(content="Query"),
        AIMessage(
            content="",
            tool_calls=[
                {"name": "execute_sql", "args": {"query": "SELECT 1"}, "id": "1"}
            ],
        ),
        ToolMessage(content="Result data", tool_call_id="1"),
    ]

    count = estimate_messages_tokens(messages, system_prompt="System prompt")

    assert count >= 10


def test_extract_usage_from_langchain_usage_metadata():
    message = AIMessage(content="hello")
    message.usage_metadata = {  # type: ignore[attr-defined]
        "input_tokens": 100,
        "output_tokens": 50,
        "total_tokens": 150,
    }

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 100
    assert usage.output_tokens == 50
    assert usage.total_tokens == 150
    assert usage.source == "provider_usage"
    assert usage.confidence == "exact"


def test_extract_usage_from_openai_response_metadata():
    message = AIMessage(
        content="hello",
        response_metadata={
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "total_tokens": 15,
            }
        },
    )

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 10
    assert usage.output_tokens == 5
    assert usage.total_tokens == 15


def test_extract_usage_from_ollama_style_response_metadata():
    message = AIMessage(
        content="hello",
        response_metadata={
            "usage": {
                "prompt_eval_count": 12,
                "eval_count": 8,
            }
        },
    )

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 12
    assert usage.output_tokens == 8
    assert usage.total_tokens == 20


def test_extract_usage_from_object_response_metadata():
    message = AIMessage(
        content="hello",
        response_metadata={
            "usage": SimpleNamespace(prompt_tokens=7, completion_tokens=3)
        },
    )

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 7
    assert usage.output_tokens == 3
    assert usage.total_tokens == 10


def test_extract_usage_returns_none_when_missing():
    message = AIMessage(content="hello")

    usage = extract_usage_from_message(message)

    assert usage is None


def test_extract_usage_from_zero_tokens_via_usage_metadata():
    """Zero is a valid token count; should be preserved, not dropped by or-chain."""
    message = AIMessage(content="hello")
    message.usage_metadata = {  # type: ignore[attr-defined]
        "input_tokens": 0,
        "output_tokens": 0,
        "total_tokens": 0,
    }

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0
    assert usage.source == "provider_usage"
    assert usage.confidence == "exact"


def test_extract_usage_from_zero_tokens_via_response_metadata():
    """vLLM-style: response_metadata with all-zero usage."""
    message = AIMessage(
        content="hello",
        response_metadata={
            "usage": {
                "prompt_tokens": 0,
                "completion_tokens": 0,
                "total_tokens": 0,
            }
        },
    )

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 0
    assert usage.total_tokens == 0


def test_extract_usage_mixed_zero_and_nonzero():
    """input_tokens=0 but output_tokens=50 — zero should not block output."""
    message = AIMessage(content="hello")
    message.usage_metadata = {  # type: ignore[attr-defined]
        "input_tokens": 0,
        "output_tokens": 50,
        "total_tokens": 50,
    }

    usage = extract_usage_from_message(message)

    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 50
    assert usage.total_tokens == 50


def test_token_source_literal_has_no_removed_label():
    """D9: nothing produces llama_cpp_tokenize once the native library is gone."""
    sources = set(get_args(TokenCountSource))
    assert "llama_cpp_tokenize" not in sources
    assert sources == {"provider_usage", "tiktoken", "heuristic"}


def test_every_remaining_source_still_produces_usage():
    for source in sorted(get_args(TokenCountSource)):
        usage = TokenUsage(
            input_tokens=10,
            output_tokens=5,
            total_tokens=15,
            source=source,
            confidence="exact" if source == "provider_usage" else "estimated",
        )
        assert usage.to_dict()["source"] == source
