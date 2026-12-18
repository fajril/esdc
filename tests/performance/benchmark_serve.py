"""Warm ASGI latency including LangGraph and real provider schema conversion.

Run explicitly: uv run --with pytest-benchmark pytest tests/performance/benchmark_serve.py --benchmark-only
"""

import asyncio
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langchain_core.outputs import (
    ChatGeneration,
    ChatGenerationChunk,
    ChatResult,
)
from langchain_openai import ChatOpenAI

from esdc.chat import tools
from esdc.configs import Config
from esdc.providers.openai_compatible import OpenAICompatibleProvider
from esdc.server.app import create_app


@pytest.mark.allow_provider_config
@pytest.mark.parametrize("steps", [0, 2, 10])
def test_serve_chat(benchmark, isolated_config, monkeypatch, steps):
    """Measure one request, asserting it performs exactly the target tool work."""
    monkeypatch.delenv("ESDC_SERVE_WARM_EMBEDDINGS", raising=False)
    monkeypatch.delenv("ESDC_SERVE_WARM_PROVIDERS", raising=False)
    config = {
        "provider_type": "openai_compatible",
        "model": "local-fixture",
        "base_url": "http://127.0.0.1:1/v1",
        "api_key": "local-only",
    }
    monkeypatch.setattr(Config, "get_provider_config", lambda: config.copy())

    def completion(messages) -> dict[str, Any]:
        n = sum(isinstance(m, ToolMessage) for m in messages)
        if n < steps:
            return {
                "content": "",
                "tool_calls": [
                    {
                        "name": "sql_executor",
                        "args": {"query": f"select {n}"},
                        "id": f"q{n}",
                    }
                ],
            }
        return {"content": "synthetic_reply"}

    async def stream(self, messages, *args, **kwargs):
        await asyncio.sleep(0)
        yield ChatGenerationChunk(message=AIMessageChunk(**completion(messages)))

    async def generate(self, messages, *args, **kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(**completion(messages)))]
        )

    monkeypatch.setattr(ChatOpenAI, "_astream", stream)
    monkeypatch.setattr(ChatOpenAI, "_agenerate", generate)
    with (
        patch.object(
            OpenAICompatibleProvider, "get_context_length_from_api", return_value=65536
        ),
        patch.object(tools, "_execute_sql_sync", return_value="synthetic_tool") as sql,
        TestClient(create_app()) as client,
    ):

        def one():
            sql.reset_mock()
            result = client.post(
                "/v1/chat/completions",
                json={
                    "messages": [
                        {"role": "user", "content": "Urutkan 10 proyek minyak terbesar"}
                    ]
                },
            )
            assert result.status_code == 200 and "synthetic_reply" in result.text, (
                result.text
            )
            assert sql.call_count == steps

        benchmark.pedantic(one, rounds=7, warmup_rounds=1, iterations=1)
