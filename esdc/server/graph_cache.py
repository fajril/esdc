"""Per-worker cache for compiled stateless agents."""

from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from esdc.chat.external_tools import (
    categorize_tools,
    convert_external_specs_to_langchain,
)
from esdc.configs import Config


@dataclass
class _Entry:
    # Retain both objects while their identities are keys, including during
    # compilation. This also works with unhashable LangChain models.
    llm: Any
    factory: Callable[..., Any]
    graph: Future[Any] = field(default_factory=Future)


class GraphCache:
    """Compile once per provider instance, sharing work across worker threads."""

    def __init__(self, capacity: int = 16):
        self._capacity = capacity
        self._entries: OrderedDict[tuple[int, int], _Entry] = OrderedDict()
        self._lock = Lock()

    def get(
        self,
        llm: Any,
        factory: Callable[..., Any],
        tools: list[dict[str, Any]] | None = None,
    ) -> tuple[Any, bool]:
        """Return (agent, reused). Call in an executor: compilation can do I/O."""
        if tools:
            _, names, specs = categorize_tools(tools)
            if names:
                # Client-supplied schemas are request data, even when two
                # requests happen to use the same tool names.
                return factory(
                    llm,
                    checkpointer=None,
                    external_tool_names=names,
                    external_tools=convert_external_specs_to_langchain(specs),
                ), False
        if Config.get_openterminal_config():
            # OpenTerminal builds tools from mutable environment settings.
            return factory(llm, checkpointer=None), False

        key = id(llm), id(factory)
        with self._lock:
            entry = self._entries.get(key)
            owner = entry is None
            if entry is None:
                entry = self._entries[key] = _Entry(llm, factory)
                if len(self._entries) > self._capacity:
                    self._entries.popitem(last=False)
            else:
                self._entries.move_to_end(key)
        if not owner:
            return entry.graph.result(), True

        # Building one model must not block unrelated providers or eviction.
        try:
            graph = factory(llm, checkpointer=None)
        except BaseException as exc:
            entry.graph.set_exception(exc)
            with self._lock:
                if self._entries.get(key) is entry:
                    del self._entries[key]
            raise
        entry.graph.set_result(graph)
        return graph, False

    def discard(self, llm: Any) -> None:
        """Release graphs when the provider runtime retires their model."""
        with self._lock:
            for key in list(self._entries):
                if key[0] == id(llm):
                    del self._entries[key]

    def clear(self) -> None:
        with self._lock:
            self._entries.clear()
