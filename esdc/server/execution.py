"""Request preparation and model event handling shared by both server protocols."""

from __future__ import annotations

import asyncio
import inspect
import json
from collections.abc import AsyncIterator, Callable
from contextlib import AsyncExitStack, asynccontextmanager
from dataclasses import dataclass, field
from time import perf_counter
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from langchain_core.language_models import BaseChatModel
from langgraph.graph.state import CompiledStateGraph

from esdc.chat.event_streamer import DEFAULT_RECURSION_LIMIT, astream_agent_events
from esdc.chat.token_counter import extract_usage_from_message
from esdc.configs import Config
from esdc.metrics import first_token, observe
from esdc.model_settings import (
    MODEL_SETTINGS_REQUIRED_MESSAGE,
    ModelConfigurationRequired,
)
from esdc.server.limits import ServeLimits
from esdc.server.title_detection import extract_user_query, get_ancillary_type

if TYPE_CHECKING:
    from esdc.server.runtime import ServerRuntime

# The graph and routes manage regular request budgets. OpenWebUI title/tag
# generations are single calls with tighter ceilings and no reasoning.
TITLE_OUTPUT_TOKENS = 64
TAGS_OUTPUT_TOKENS = 128
ANCILLARY_QUERY_CHARS = 4096


class NoProviderConfigured(Exception):  # noqa: N818
    """The server has no usable provider configuration."""


def _chat_config() -> dict[str, Any] | None:
    """Resolve the current Chat task and its ordered fallback assignments."""
    try:
        return Config.get_provider_config()
    except ModelConfigurationRequired as exc:
        raise NoProviderConfigured(MODEL_SETTINGS_REQUIRED_MESSAGE) from exc


def _effective_options(
    config: dict[str, Any],
    temperature: float | None,
    reasoning_effort: str | None,
    *,
    ancillary: bool = False,
) -> dict[str, Any]:
    # Preserve auth_method, oauth, tenant and provider-specific fields. Config
    # may share nested dictionaries with other requests; never update in place.
    options = dict(config)
    options.setdefault("provider_type", config.get("type") or "ollama")
    if temperature is not None:
        options["temperature"] = temperature
    if ancillary:
        options["reasoning_effort"] = "none"
    elif reasoning_effort is not None:
        options["reasoning_effort"] = reasoning_effort
    if fallbacks := config.get("fallback_configs"):
        # Request overrides belong to the primary. Title/tag calls disable
        # reasoning on every branch to stay within their small output budgets.
        options["fallback_configs"] = [
            _effective_options(fallback, None, None, ancillary=ancillary)
            for fallback in fallbacks
        ]
    return options


async def warmup_providers(runtime: ServerRuntime, cap: int) -> None:
    """Prepare the default provider chain and reusable graph without inference."""
    from esdc.chat.agent import create_agent
    from esdc.providers import create_llm_from_config

    config = await asyncio.to_thread(_chat_config)
    if not config:
        raise NoProviderConfigured("No provider configured")
    options = _effective_options(config, None, None)
    async with runtime.provider(
        options, create_llm_from_config, max_output_tokens=cap
    ) as llm:
        if not Config.get_openterminal_config():
            await asyncio.get_running_loop().run_in_executor(
                None, runtime.graphs.get, llm, create_agent
            )


def _missing_suffix(parts: list[str], complete: str) -> str:
    """Recover complete-only replies and provider-added suffixes once."""
    if not complete:
        return ""
    if not parts:
        return complete
    sent = "".join(parts)
    return complete[len(sent) :] if complete.startswith(sent) else ""


@dataclass
class Execution:
    """State owned exclusively by one request, including its event source."""

    request_id: str | None
    event_stream: Callable[..., Any]
    stack: AsyncExitStack
    agent: Any = None
    ancillary_type: str | None = None
    ancillary_json: str | None = None
    usage: dict[str, int] | None = None
    finish_reason: str = "stop"
    _seen: set[str] = field(default_factory=set)

    def _record_usage(self, message: Any) -> None:
        usage = extract_usage_from_message(message)
        if usage is None:
            metadata = getattr(message, "response_metadata", None)
            if isinstance(metadata, dict) and (raw := metadata.get("token_usage")):
                usage = extract_usage_from_message(SimpleNamespace(usage_metadata=raw))
        if usage is None:
            return
        if self.usage is None:
            self.usage = {}
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            count = getattr(usage, key)
            self.usage[key] = self.usage.get(key, 0) + count
            observe(key, count)

    def _record_first(self, kind: str) -> None:
        if kind not in self._seen:
            self._seen.add(kind)
            first_token(text=kind == "token")

    def _source(
        self, messages: list[Any], *, stream: bool
    ) -> AsyncIterator[dict[str, Any]]:
        config = {
            "configurable": {"thread_id": self.request_id},
            "metadata": {"request_id": self.request_id},
            "recursion_limit": DEFAULT_RECURSION_LIMIT,
        }
        if self.event_stream is astream_agent_events:
            # Only the native graph has the expected node names and update
            # payloads. Custom adapters (including graph proxies) keep v2.
            if not stream and type(self.agent) is CompiledStateGraph:
                return self.event_stream(
                    self.agent, messages, config=config, updates_only=True
                )
        else:
            # Existing two-argument adapters do not accept RunnableConfig.
            try:
                inspect.signature(self.event_stream).bind(
                    self.agent, messages, config=config
                )
            except (TypeError, ValueError):
                return self.event_stream(self.agent, messages)
        return self.event_stream(self.agent, messages, config=config)

    async def events(
        self, messages: list[Any], *, stream: bool = True
    ) -> AsyncIterator[dict[str, Any]]:
        """Normalize complete-only messages without duplicating streamed tokens."""
        if self.ancillary_json is not None:
            yield {"type": "token", "content": self.ancillary_json}
            return
        source = self._source(messages, stream=stream)
        if close := getattr(source, "aclose", None):
            self.stack.push_async_callback(close)
        parts: dict[str, list[str]] = {"token": [], "reasoning_token": []}
        async for event in source:
            kind = event["type"]
            if kind in parts:
                if not (content := event.get("content")):
                    continue
                self._record_first(kind)
                parts[kind].append(content)
            elif kind == "message_complete":
                message = event["ai_message"]
                self._record_usage(message)
                metadata = getattr(message, "response_metadata", {}) or {}
                reason = metadata.get("finish_reason") or metadata.get("stop_reason")
                if reason in ("length", "max_tokens", "max_output_tokens"):
                    self.finish_reason = "length"
                extra = getattr(message, "additional_kwargs", {}) or {}
                reasoning = extra.get("reasoning_content") or getattr(
                    message, "reasoning_content", ""
                )
                text = getattr(message, "content", "")
                if isinstance(text, list):
                    text = "".join(
                        part if isinstance(part, str) else part.get("text", "")
                        for part in text
                        if isinstance(part, str)
                        or (isinstance(part, dict) and part.get("type") == "text")
                    )
                for token_type, complete in (
                    ("reasoning_token", reasoning),
                    ("token", text),
                ):
                    if isinstance(complete, str):
                        suffix = _missing_suffix(parts[token_type], complete)
                        if suffix:
                            self._record_first(token_type)
                            yield {"type": token_type, "content": suffix}
                    parts[token_type].clear()
            yield event


class _AncillaryModel:
    """Capture usage from the title/tag generators before they discard metadata."""

    def __init__(self, llm: Any, run: Execution):
        self.llm = llm
        self.run = run

    async def ainvoke(self, messages: list[Any]) -> Any:
        # The generator acquires the same LLM slot as regular graph calls.
        if isinstance(self.llm, BaseChatModel):
            reply = await self.llm.ainvoke(
                messages, config={"metadata": {"request_id": self.run.request_id}}
            )
        else:
            reply = await self.llm.ainvoke(messages)
        self.run._record_usage(reply)
        return reply


@asynccontextmanager
async def prepare_execution(
    input_messages: str | list[Any],
    *,
    temperature: float | None,
    reasoning_effort: str | None,
    max_output_tokens: int | None,
    request_id: str | None,
    llm_factory: Callable[..., Any],
    agent_factory: Callable[..., Any],
    event_stream: Callable[..., Any],
    title_generator: Callable[..., Any],
    tags_generator: Callable[..., Any],
    tools: list[dict[str, Any]] | None = None,
) -> AsyncIterator[Execution]:
    """Lease a worker model through the entire request and close streams first."""
    from esdc.server.runtime import ServerRuntime, active_runtime

    start = perf_counter()
    config = await asyncio.to_thread(_chat_config)
    if not config:
        raise NoProviderConfigured("No provider configured")
    ancillary = get_ancillary_type(input_messages)
    cap = max(1, max_output_tokens or ServeLimits.max_output_tokens)
    if ancillary:
        cap = min(
            cap, TAGS_OUTPUT_TOKENS if ancillary == "tags" else TITLE_OUTPUT_TOKENS
        )
    options = _effective_options(
        config, temperature, reasoning_effort, ancillary=bool(ancillary)
    )
    async with AsyncExitStack() as stack:
        runtime = active_runtime.get()
        if runtime is None:
            runtime = ServerRuntime()
            stack.push_async_callback(runtime.aclose)
        llm = await stack.enter_async_context(
            runtime.provider(options, llm_factory, max_output_tokens=cap)
        )
        observe("provider_setup_ms", (perf_counter() - start) * 1000)
        run = Execution(request_id, event_stream, stack, ancillary_type=ancillary)
        if ancillary:
            key = "tags" if ancillary == "tags" else "title"
            generator = tags_generator if key == "tags" else title_generator
            query = extract_user_query(input_messages)[:ANCILLARY_QUERY_CHARS]
            result = await generator(_AncillaryModel(llm, run), query)
            if key == "tags" and isinstance(result, list):
                value = [str(tag)[:100] for tag in result[:3]]
            else:
                value = str(result)[: 100 if key == "tags" else 50]
            run.ancillary_json = json.dumps({key: value}, ensure_ascii=False)
            run._record_first("token")
        else:
            start = perf_counter()
            # Avoid propagating request-local callback contexts into a graph
            # that will outlive the request which triggered compilation.
            run.agent, reused = await asyncio.get_running_loop().run_in_executor(
                None, runtime.graphs.get, llm, agent_factory, tools
            )
            observe("graph_setup_ms", (perf_counter() - start) * 1000)
            observe("graph_cache_hit" if reused else "graph_cache_miss")
        yield run
