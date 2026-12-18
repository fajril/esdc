"""One provider pool per ASGI lifespan and event loop."""

from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from contextvars import Context, ContextVar
from copy import deepcopy
from dataclasses import dataclass, field
from threading import Lock
from typing import Any

from esdc.metrics import observe
from esdc.providers.clients import close_model
from esdc.providers.metadata import ProviderBuild, ProviderCache
from esdc.server.graph_cache import GraphCache

active_runtime: ContextVar[ServerRuntime | None] = ContextVar(
    "active_runtime", default=None
)


@dataclass
class _Entry:
    factory: Callable[..., Any]
    build: ProviderBuild
    ready: asyncio.Future[Any]
    users: int = 0
    retired: bool = False
    unused: asyncio.Event = field(default_factory=asyncio.Event)

    def retire(self) -> None:
        self.retired = True
        if not self.users:
            self.unused.set()


class ServerRuntime:
    """Lease models until the request (including streaming) has finished.

    The owning loop serializes pool mutations. Worker threads share only the
    synchronized discovery and OAuth caches. Async transports cannot safely
    migrate between event loops.
    """

    def __init__(
        self,
        *,
        capacity: int = 16,
        max_workers: int = 4,
        metadata_ttl: float = 3600,
        metadata_backoff: float = 30,
        metadata_timeout: float = 2,
    ) -> None:
        if capacity < 1 or max_workers < 1:
            raise ValueError("Provider capacity and worker count must be positive")
        self.graphs = GraphCache()
        self._cache = ProviderCache(
            max_workers, metadata_ttl, metadata_backoff, metadata_timeout
        )
        self._capacity = capacity
        self._slots = asyncio.Semaphore(max_workers)
        self._models: OrderedDict[bytes, _Entry] = OrderedDict()
        self._pending: dict[bytes, _Entry] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._shutdown: asyncio.Task[None] | None = None
        self._lock = Lock()
        self._loop: asyncio.AbstractEventLoop | None = None

    def _check_loop(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            if self._loop is None:
                self._loop = loop
            elif self._loop is not loop:
                raise RuntimeError("ServerRuntime belongs to a different event loop")

    @asynccontextmanager
    async def provider(
        self,
        config: dict[str, Any],
        llm_factory: Callable[..., Any],
        *,
        max_output_tokens: int | None = None,
    ) -> AsyncIterator[Any]:
        """Share one construction per factory, ordered config and output cap."""
        self._check_loop()
        # OAuth refresh can update nested dictionaries. Never mutate a config
        # snapshot held by another request, or let a caller change a pending build.
        config = deepcopy(config)
        key = self._cache.digest((id(llm_factory), config, max_output_tokens))
        entry = await self._reserve(key, config, llm_factory, max_output_tokens)
        entry.users += 1
        try:
            yield await asyncio.shield(entry.ready)
        finally:
            entry.users -= 1
            if entry.retired and not entry.users:
                entry.unused.set()

    async def _reserve(
        self,
        key: bytes,
        config: dict[str, Any],
        factory: Callable[..., Any],
        cap: int | None,
    ) -> _Entry:
        while self._shutdown is None:
            if key in self._pending:
                observe("provider_cache_wait")
                return self._pending[key]
            entry = self._models.get(key)
            if entry is not None:
                if (
                    time.monotonic() < entry.build.expires
                    and time.time() < entry.build.oauth_expires
                ):
                    self._models.move_to_end(key)
                    observe("provider_cache_hit")
                    return entry
                self._models.pop(key).retire()

            # Bound submissions as well as running threads. A cancelled waiter
            # must not free a slot while its factory is still executing.
            await self._slots.acquire()
            if self._shutdown or key in self._pending or key in self._models:
                self._slots.release()
                continue
            ready = asyncio.get_running_loop().create_future()
            observe("provider_cache_miss")
            entry = _Entry(factory, ProviderBuild(self._cache), ready)
            self._pending[key] = entry
            # A cached task must never retain request context (callbacks,
            # tracing state, etc.) from the first user of the model.
            task = Context().run(
                asyncio.create_task, self._lifetime(key, entry, config, cap)
            )
            self._tasks.add(task)
            task.add_done_callback(self._tasks.discard, context=Context())
            return entry
        raise RuntimeError("ServerRuntime is closed")

    async def _lifetime(
        self, key: bytes, entry: _Entry, config: dict[str, Any], cap: int | None
    ) -> None:
        try:
            llm = await asyncio.to_thread(
                entry.build.create, entry.factory, config, cap
            )
        except asyncio.CancelledError:
            entry.ready.cancel()
            return
        except Exception as exc:
            entry.ready.set_exception(exc)
            # The original waiter may have disconnected during construction.
            entry.ready.exception()
            return
        finally:
            del config
            del self._pending[key]
            self._slots.release()

        if self._shutdown is None:
            self._models[key] = entry
            if len(self._models) > self._capacity:
                self._models.popitem(last=False)[1].retire()
        else:
            entry.retire()
        entry.ready.set_result(llm)
        await entry.unused.wait()
        self.graphs.discard(llm)
        await close_model(llm)

    async def _drain(self) -> None:
        for entry in self._models.values():
            entry.retire()
        self._models.clear()
        await asyncio.gather(*self._tasks)
        self.graphs.clear()
        await asyncio.to_thread(self._cache.close)

    async def aclose(self) -> None:
        """Stop admission, drain pending builds and leases, then close clients."""
        self._check_loop()
        if self._shutdown is None:
            self._shutdown = Context().run(asyncio.create_task, self._drain())
        await asyncio.shield(self._shutdown)
