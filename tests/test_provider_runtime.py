"""Provider lifetimes, metadata and failover without live model calls."""

import asyncio
import subprocess
import sys
import threading
import time
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from esdc.providers import (
    ProviderFallbackChatModel,
    create_llm_from_config,
    get_provider,
)
from esdc.providers.base import Provider
from esdc.server.runtime import ServerRuntime, active_runtime


def test_registry_does_not_import_sdks_until_selected():
    subprocess.run(
        [
            sys.executable,
            "-c",
            """
import sys
from esdc.providers import PROVIDER_CLASSES, get_provider, list_provider_types
assert 'google' in PROVIDER_CLASSES
assert 'ollama' in list_provider_types()
assert not any(name.startswith('langchain_') for name in sys.modules)
from esdc.providers import OllamaProvider
assert get_provider('ollama') is OllamaProvider
assert 'langchain_ollama' in sys.modules
assert 'langchain_google_genai' not in sys.modules
assert 'langchain_anthropic' not in sys.modules
""",
        ],
        check=True,
    )


async def test_cancelled_leader_does_not_cancel_single_flight_or_leak_context():
    runtime = ServerRuntime(max_workers=1)
    loop = asyncio.get_running_loop()
    started = asyncio.Event()
    release = threading.Event()
    request: ContextVar[str | None] = ContextVar("request", default=None)
    model = SimpleNamespace(aclose=AsyncMock())
    builds = []

    def factory(config):
        builds.append((threading.get_ident(), request.get()))
        loop.call_soon_threadsafe(started.set)
        assert release.wait(5)
        return model

    async def get():
        async with runtime.provider({"model": "one"}, factory) as llm:
            return llm

    request.set("first request")
    first = asyncio.create_task(get())
    try:
        await asyncio.wait_for(started.wait(), 2)
        followers = [asyncio.create_task(get()) for _ in range(8)]
        first.cancel()
        with pytest.raises(asyncio.CancelledError):
            await first
        release.set()
        assert all(llm is model for llm in await asyncio.gather(*followers))
        assert await get() is model
        assert len(builds) == 1
        assert builds[0][0] != threading.get_ident()
        assert builds[0][1] is None
        assert active_runtime.get() is None
    finally:
        release.set()
        await runtime.aclose()
    model.aclose.assert_awaited_once()


async def test_abandoned_build_drains_even_if_shutdown_waiter_is_cancelled():
    runtime = ServerRuntime()
    started = threading.Event()
    release = threading.Event()
    model = SimpleNamespace(close=Mock())

    def factory(_config):
        started.set()
        assert release.wait(5)
        return model

    async def get():
        async with runtime.provider({}, factory):
            pytest.fail("Cancelled request should not enter the lease")

    waiter = asyncio.create_task(get())
    assert await asyncio.to_thread(started.wait, 2)
    waiter.cancel()
    with pytest.raises(asyncio.CancelledError):
        await waiter
    shutdown = asyncio.create_task(runtime.aclose())
    await asyncio.sleep(0)
    shutdown.cancel()
    with pytest.raises(asyncio.CancelledError):
        await shutdown
    release.set()
    await asyncio.wait_for(runtime.aclose(), 2)
    model.close.assert_called_once()
    with pytest.raises(RuntimeError, match="closed"):
        async with runtime.provider({}, factory):
            pass


async def test_lru_retirement_waits_for_last_lease_and_discards_graphs():
    runtime = ServerRuntime(capacity=1)
    runtime.graphs = Mock()
    closed = asyncio.Event()
    first = SimpleNamespace(aclose=AsyncMock(side_effect=closed.set))
    second = SimpleNamespace(aclose=AsyncMock())
    factory = Mock(side_effect=[first, second])
    async with runtime.provider({}, factory):
        async with runtime.provider({}, factory):
            async with runtime.provider({}, factory, max_output_tokens=64) as model:
                assert model is second
                assert len(runtime._models) == 1
            first.aclose.assert_not_awaited()
        shutdown = asyncio.create_task(runtime.aclose())
        await asyncio.sleep(0)
        assert not shutdown.done()
        first.aclose.assert_not_awaited()
    await asyncio.wait_for(shutdown, 2)
    assert closed.is_set()
    first.aclose.assert_awaited_once()
    second.aclose.assert_awaited_once()
    runtime.graphs.discard.assert_any_call(first)
    runtime.graphs.discard.assert_any_call(second)
    runtime.graphs.clear.assert_called_once()
    assert factory.call_args.kwargs == {"max_output_tokens": 64}


async def test_failed_factory_retries_and_keys_isolate_options_and_credentials():
    runtime = ServerRuntime()
    configs = [
        {"name": "primary", "api_key": "test-secret", "temperature": 0.5},
        {"name": "primary", "api_key": "rotated", "temperature": 0.5},
        {"name": "primary", "api_key": "rotated", "temperature": 0.0},
        {"fallback_configs": [{"model": "a"}, {"model": "b"}]},
        {"fallback_configs": [{"model": "b"}, {"model": "a"}]},
    ]
    models = [object() for _ in configs]
    factory = Mock(side_effect=[ValueError("bad config"), *models])
    try:
        with pytest.raises(ValueError, match="bad config"):
            async with runtime.provider(configs[0], factory):
                pass
        for _ in range(2):
            for config, expected in zip(configs, models, strict=True):
                async with runtime.provider(config, factory) as model:
                    assert model is expected
        assert all(isinstance(key, bytes) and len(key) == 32 for key in runtime._models)
        assert "test-secret" not in repr(runtime._models.keys())
    finally:
        await runtime.aclose()


async def test_legacy_factory_and_internal_type_error():
    runtime = ServerRuntime()

    def legacy(config):
        return config["model"]

    failing = Mock(side_effect=TypeError("construction failed"))
    try:
        async with runtime.provider(
            {"model": "legacy"}, legacy, max_output_tokens=8
        ) as value:
            assert value == "legacy"
        with pytest.raises(TypeError, match="construction failed"):
            async with runtime.provider({}, failing, max_output_tokens=8):
                pass
        failing.assert_called_once_with({}, max_output_tokens=8)
    finally:
        await runtime.aclose()


class _Model(BaseChatModel):
    primary: bool = False
    _esdc_context_length: int = 0

    @property
    def _llm_type(self):
        return "test"

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if self.primary and messages[0].content == "secondary":
            raise RuntimeError("unavailable")
        return ChatResult(generations=[ChatGeneration(message=AIMessage("ok"))])


async def test_fallback_context_and_selected_provider_are_request_local():
    models = [_Model(primary=True), _Model()]
    models[0]._esdc_context_length = 131072
    models[1]._esdc_context_length = 65536
    llm = ProviderFallbackChatModel(
        models=[*models],
        provider_names=["primary", "secondary"],
        model_names=["a", "b"],
    )
    assert llm._esdc_context_length == 65536
    both = asyncio.Event()
    ready = []

    async def ask(name):
        await llm.ainvoke(name)
        ready.append(name)
        if len(ready) == 2:
            both.set()
        await both.wait()
        return llm.last_provider_name, llm.last_model_name

    assert await asyncio.gather(ask("primary"), ask("secondary")) == [
        ("primary", "a"),
        ("secondary", "b"),
    ]
    assert llm.last_provider_name is llm.last_model_name is None


class _Discovery(Provider):
    @classmethod
    def create_llm(cls, model=None, **kwargs):
        llm = _Model()
        llm._esdc_context_length = cls.get_actual_context_length(
            model or "", kwargs.get("api_key"), kwargs.get("base_url")
        )
        return llm


async def test_metadata_single_flight_across_variants_expiry_and_failure(monkeypatch):
    runtime = ServerRuntime(metadata_ttl=100, metadata_backoff=10)
    now = 1000
    clock = SimpleNamespace(monotonic=lambda: now, time=time.time)
    monkeypatch.setattr("esdc.providers.metadata.time", clock)
    monkeypatch.setattr("esdc.server.runtime.time", clock)
    monkeypatch.setattr("esdc.providers.get_provider", lambda _: _Discovery)
    started = threading.Event()
    release = threading.Event()
    responses = iter([65536, 0, 8192, 16384, 4096])

    def discover(*_):
        started.set()
        assert release.wait(5)
        return next(responses)

    lookup = Mock(side_effect=discover)
    monkeypatch.setattr(_Discovery, "get_context_length_from_api", lookup)
    config = {"provider_type": "openai_compatible", "model": "x", "api_key": "one"}

    async def get(cap, **opts):
        async with runtime.provider(
            {**config, **opts}, create_llm_from_config, max_output_tokens=cap
        ) as model:
            return model._esdc_context_length

    try:
        jobs = asyncio.gather(*(get(i + 1, temperature=i / 10) for i in range(8)))
        assert await asyncio.to_thread(started.wait, 2)
        assert lookup.call_count == 1
        release.set()
        assert await jobs == [65536] * 8
        assert await get(10) == 65536
        assert lookup.call_count == 1
        now += 101
        assert await get(10) == 32768
        now += 9
        assert await get(20) == 32768
        assert lookup.call_count == 2
        now += 2
        assert await get(20) == 8192
        assert await get(20, api_key="two") == 16384
        assert await get(20, tenant="other") == 4096
        assert lookup.call_count == 5
    finally:
        release.set()
        await runtime.aclose()


async def test_metadata_timeout_uses_static_context_and_bounds_outstanding_work(
    monkeypatch,
):
    runtime = ServerRuntime(max_workers=1, metadata_timeout=0.02)
    release = threading.Event()
    lookup = Mock(side_effect=lambda *_: release.wait(5))
    monkeypatch.setattr("esdc.providers.get_provider", lambda _: _Discovery)
    monkeypatch.setattr(_Discovery, "get_context_length_from_api", lookup)

    async def get(name):
        config = {"provider_type": "ollama", "model": name}
        async with runtime.provider(config, create_llm_from_config) as model:
            return model._esdc_context_length

    try:
        assert await asyncio.wait_for(get("slow"), 1) == 32768
        assert await asyncio.wait_for(get("another"), 1) == 32768
        assert lookup.call_count == 1
    finally:
        release.set()
        await runtime.aclose()


async def test_ollama_default_and_context_discovery_are_bounded_and_shared():
    runtime = ServerRuntime(metadata_timeout=1.5)
    config = {"provider_type": "ollama", "base_url": "http://localhost:1111"}
    try:
        with (
            patch("ollama.Client") as client,
            patch("esdc.providers.ollama.ChatOllama", side_effect=lambda **_: _Model()),
        ):
            sdk = client.return_value
            sdk.list.return_value.models = [SimpleNamespace(model="llama3.2")]
            sdk.show.return_value = {"model_info": {"model.context_length": 70707}}
            for cap in (10, 20):
                async with runtime.provider(
                    config, create_llm_from_config, max_output_tokens=cap
                ) as model:
                    assert model._esdc_context_length == 70707
            assert client.call_args.kwargs == {
                "host": "http://localhost:1111",
                "timeout": 1.5,
            }
            sdk.list.assert_called_once()
            sdk.show.assert_called_once_with("llama3.2")
            assert sdk.close.call_count == 2
    finally:
        await runtime.aclose()


async def test_oauth_refresh_shared_across_caps_then_rotated_again(monkeypatch):
    now = 1234567890
    clock = SimpleNamespace(monotonic=time.monotonic, time=lambda: now)
    for module in (
        "esdc.providers.metadata",
        "esdc.server.runtime",
        "esdc.providers.openai",
        "esdc.auth.oauth",
    ):
        monkeypatch.setattr(module + ".time", clock)
    config = {
        "provider_type": "openai",
        "name": "work",
        "model": "gpt-4o",
        "auth_method": "oauth",
        "oauth": {"access_token": "stale", "refresh_token": "r1", "expires_at": 1},
    }
    refresh = Mock(
        side_effect=[
            {"access_token": "new", "refresh_token": "r2", "expires_in": 3600},
            {"access_token": "next", "refresh_token": "r3", "expires_in": 3600},
        ]
    )
    persist = Mock()
    monkeypatch.setattr("esdc.auth.refresh_access_token", refresh)
    monkeypatch.setattr("esdc.configs.Config.persist_provider_oauth", persist)
    runtime = ServerRuntime()

    async def get(cap):
        async with runtime.provider(
            config, create_llm_from_config, max_output_tokens=cap
        ) as model:
            assert model.max_tokens == cap
            assert model._esdc_max_output_tokens == cap
            assert model.stream_usage
            assert model._esdc_provider_name == "work"
            return model.openai_api_key.get_secret_value()

    try:
        assert await asyncio.gather(get(64), get(256)) == ["new", "new"]
        refresh.assert_called_once_with("r1")
        assert persist.call_args.args[0] == "work"
        assert config["oauth"]["access_token"] == "stale"
        now += 3541
        assert await get(64) == "next"
        refresh.assert_called_with("r2")
        assert persist.call_count == 2
    finally:
        await runtime.aclose()


async def test_sdk_transports_isolated_across_models_and_lifespans():
    cfg = {
        "provider_type": "openai_compatible",
        "base_url": "http://localhost:9999/v1",
        "model": "foo",
        "api_key": "test",
        "fallback_configs": [
            {"provider_type": "anthropic", "model": "bar", "api_key": "test"}
        ],
    }
    first, second = ServerRuntime(), ServerRuntime()

    async def clients(runtime):
        async with runtime.provider(
            cfg, create_llm_from_config, max_output_tokens=32
        ) as llm:
            primary, fallback = llm.models
            assert llm._esdc_context_length == 65536
            assert primary.max_tokens == fallback.max_tokens == 32
            return (
                primary.root_client,
                primary.root_async_client,
                fallback._client,
                fallback._async_client,
            )

    try:
        with (
            patch.object(
                get_provider("openai_compatible"),
                "get_context_length_from_api",
                return_value=131072,
            ),
            patch.object(
                get_provider("anthropic"),
                "get_context_length_from_api",
                return_value=65536,
            ),
        ):
            old, new = await asyncio.gather(clients(first), clients(second))
        await first.aclose()
        assert all(client.is_closed() for client in old)
        assert not any(client.is_closed() for client in new)
    finally:
        await asyncio.gather(first.aclose(), second.aclose())
    assert all(client.is_closed() for client in new)


async def test_smallest_server_window_limits_every_sdk_and_reserve(monkeypatch):
    from esdc.chat.tool_binding import output_reserve

    # Exercise real SDK fields (including Pydantic aliases) without any I/O.
    for name in ("anthropic", "google", "ollama"):
        provider = get_provider(name)
        assert provider is not None
        monkeypatch.setattr(
            provider,
            "get_context_length_from_api",
            Mock(return_value=4096 if name == "ollama" else 65536),
        )
    primary = {"provider_type": "openai", "model": "gpt-4", "api_key": "test"}
    chain = {
        **primary,
        "fallback_configs": [
            {"provider_type": "anthropic", "model": "claude", "api_key": "test"},
            {"provider_type": "google", "model": "gemini-2.5-pro", "api_key": "test"},
            {"provider_type": "ollama", "model": "small"},
        ],
    }
    runtime = ServerRuntime()
    try:
        async with runtime.provider(
            primary, create_llm_from_config, max_output_tokens=8192
        ) as existing:
            assert existing.max_tokens == existing._esdc_max_output_tokens == 2048
            async with runtime.provider(
                chain, create_llm_from_config, max_output_tokens=8192
            ) as llm:
                assert llm._esdc_context_length == 4096
                assert llm._esdc_max_output_tokens == output_reserve(llm, 4096) == 1024
                openai, anthropic, google, ollama = llm.models
                assert openai.max_tokens == anthropic.max_tokens == 1024
                assert openai._default_params["max_completion_tokens"] == 1024
                assert google.max_output_tokens == ollama.num_predict == 1024
                assert all(m._esdc_max_output_tokens == 1024 for m in llm.models)
            async with runtime.provider(
                primary, create_llm_from_config, max_output_tokens=32
            ) as small:
                assert small.max_tokens == small._esdc_max_output_tokens == 32
            assert existing.max_tokens == existing._esdc_max_output_tokens == 2048
    finally:
        await runtime.aclose()


async def test_output_limit_floor_applies_only_to_server_owned_models(monkeypatch):
    class Tiny(_Model):
        max_tokens: int
        _esdc_context_length: int = 3

    class ProviderStub:
        @staticmethod
        def create_llm(**kwargs):
            return Tiny(max_tokens=kwargs["max_completion_tokens"])

    monkeypatch.setattr("esdc.providers.get_provider", lambda _: ProviderStub)
    config = {"provider_type": "openai"}
    cli = create_llm_from_config(config, max_output_tokens=8192)
    assert isinstance(cli, Tiny)
    runtime = ServerRuntime()
    try:
        async with runtime.provider(
            config, create_llm_from_config, max_output_tokens=8192
        ) as model:
            assert model.max_tokens == model._esdc_max_output_tokens == 1
        async with runtime.provider(config, lambda _: cli, max_output_tokens=8192):
            assert cli.max_tokens == 8192
    finally:
        await runtime.aclose()


@pytest.mark.parametrize("name", ["ollama", "ollama_cloud"])
def test_ollama_merges_timeouts_headers_and_output_limit(name):
    provider = get_provider(name)
    assert provider is not None
    with (
        patch.object(provider, "get_context_length_from_api", return_value=65536),
        patch(f"esdc.providers.{name}.ChatOllama") as chat,
    ):
        create_llm_from_config(
            {"provider_type": name, "model": "m", "api_key": "key"},
            max_output_tokens=100,
            timeout_seconds=17,
        )
        kwargs = chat.call_args.kwargs
        assert kwargs["num_predict"] == 100
        for key in ("sync_client_kwargs", "async_client_kwargs"):
            assert kwargs[key]["timeout"] == 17
        shared = {"headers": {"x-test": "shared"}, "timeout": 10}
        provider.create_llm(
            model="m",
            api_key="key",
            client_kwargs=shared,
            async_client_kwargs={"headers": {"x-async": "yes"}, "timeout": 3},
        )
        kwargs = chat.call_args.kwargs
        assert kwargs["sync_client_kwargs"]["timeout"] == 10
        assert kwargs["async_client_kwargs"]["timeout"] == 3
        headers = kwargs["async_client_kwargs"]["headers"]
        assert headers["x-test"] == "shared"
        assert headers["x-async"] == "yes"
        if name == "ollama_cloud":
            assert headers["Authorization"] == "Bearer key"
        assert shared == {"headers": {"x-test": "shared"}, "timeout": 10}
