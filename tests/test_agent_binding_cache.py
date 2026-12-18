"""Provider conversion parity and isolation of graph-local definitions."""

import asyncio
from collections.abc import Mapping
from typing import Any
from unittest.mock import AsyncMock, MagicMock

from langchain_anthropic import ChatAnthropic
from langchain_core.runnables import Runnable, RunnableBinding, RunnableWithFallbacks
from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from esdc.chat.agent import _detect_context_length
from esdc.chat.openterminal import get_openterminal_tools, run_command
from esdc.chat.skills import discover_skills
from esdc.chat.tool_binding import ToolBindings, output_reserve
from esdc.chat.tools import execute_sql, get_schema
from esdc.providers import ProviderFallbackChatModel


def _binding_kwargs(binding: Runnable) -> Mapping[str, Any]:
    assert isinstance(binding, RunnableBinding)
    return binding.kwargs


async def test_native_bindings_match_each_fallback_and_preserve_order():
    primary = ChatOpenAI(
        model="gpt-4o", api_key=SecretStr("test-key"), max_completion_tokens=2048
    )
    fallback = ChatAnthropic(
        model_name="claude-3",
        api_key=SecretStr("test-key"),
        max_tokens_to_sample=4096,
        timeout=None,
        stop=None,
    )
    object.__setattr__(primary, "_esdc_context_length", 65536)
    object.__setattr__(fallback, "_esdc_context_length", 49152)
    model = ProviderFallbackChatModel(
        models=[primary, fallback],
        provider_names=["openai", "anthropic"],
        model_names=["gpt-4o", "claude-3"],
    )
    tools = [get_schema, execute_sql]
    cache = ToolBindings(model, {t.name: t for t in tools})
    names = tuple(t.name for t in tools)
    bound, cost = await cache.get(names)
    cached, cached_cost = await cache.get(names)
    assert cached is bound and cost == cached_cost and cost > 0
    assert isinstance(bound, RunnableWithFallbacks)
    primary_kwargs = _binding_kwargs(bound.runnable)
    fallback_kwargs = _binding_kwargs(bound.fallbacks[0])
    assert primary_kwargs == _binding_kwargs(primary.bind_tools(tools))
    assert fallback_kwargs == _binding_kwargs(fallback.bind_tools(tools))
    assert "function" in primary_kwargs["tools"][0]
    assert "input_schema" in fallback_kwargs["tools"][0]
    reversed_bound, _ = await cache.get(names[::-1])
    assert isinstance(reversed_bound, RunnableWithFallbacks)
    assert _binding_kwargs(reversed_bound.runnable) == _binding_kwargs(
        primary.bind_tools(tools[::-1])
    )
    assert _detect_context_length(model) == 49152
    assert output_reserve(model, 49152) == 4096


async def test_identical_names_in_different_graphs_have_different_schemas():
    model = ChatOpenAI(model="gpt-4o", api_key=SecretStr("test-key"))
    first = get_schema.model_copy(update={"description": "one"})
    second = get_schema.model_copy(update={"description": "two"})
    bindings = [ToolBindings(model, {t.name: t}) for t in (first, second)]
    results = await asyncio.gather(*(b.get((get_schema.name,)) for b in bindings))
    descriptions = [
        _binding_kwargs(binding)["tools"][0]["function"]["description"]
        for binding, _ in results
    ]
    assert descriptions == ["one", "two"]


async def test_openterminal_settings_stay_with_each_graph(monkeypatch):
    original = run_command.description
    config = {"url": "https://one.test", "api_key": "key1", "packages": "one"}
    monkeypatch.setattr("esdc.configs.Config.get_openterminal_config", lambda: config)
    monkeypatch.setattr("esdc.configs.Config.get_openwebui_config", lambda: None)
    first = get_openterminal_tools()
    config.update(url="https://two.test", api_key="key2", packages="two")
    second = get_openterminal_tools()
    config.clear()
    assert first and second and first[0] is not second[0]
    assert "available: one." in first[0].description
    assert "available: two." in second[0].description
    assert run_command.description == original
    seen = []

    async def post(url, *, headers, **kwargs):
        await asyncio.sleep(0)
        seen.append((url, headers["Authorization"]))
        response = MagicMock()
        response.json.return_value = {"status": "done", "exit_code": 0, "output": url}
        return response

    client = MagicMock()
    client.return_value.__aenter__.return_value.post = AsyncMock(side_effect=post)
    monkeypatch.setattr("esdc.chat.openterminal.httpx.AsyncClient", client)
    replies = await asyncio.gather(
        first[0].ainvoke({"command": "pwd"}), second[0].ainvoke({"command": "pwd"})
    )
    assert replies == ["https://one.test/execute", "https://two.test/execute"]
    assert sorted(seen) == [(replies[0], "Bearer key1"), (replies[1], "Bearer key2")]


def test_cached_skill_data_is_isolated_and_loaded_once(tmp_path, monkeypatch):
    import esdc.chat.skills as skills

    path = tmp_path / "sample"
    path.mkdir()
    (path / "skill.yaml").write_text("name: sample\ntriggers: [one]\n")
    monkeypatch.setattr(skills, "_SKILLS_DIR", tmp_path)
    loaded = discover_skills()
    assert loaded[0].triggers == ("one",)
    loaded.clear()
    monkeypatch.setattr(skills, "_load_skill", lambda *_: None)
    again = discover_skills()
    assert len(again) == 1 and again[0].triggers == ("one",)
