"""Request-scoped measurements and resource gates shared by server and tools.

Importing this module never starts the HTTP server. CLI jobs and the TUI have
no request context, so instrumentation there is a no-op.
"""

import asyncio
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from threading import Lock


@dataclass
class RequestMetrics:
    started: float
    slots: dict[str, asyncio.Semaphore]
    request_id: str = ""
    values: dict[str, float] = field(default_factory=dict)
    lock: Lock = field(default_factory=Lock)


current_request: ContextVar[RequestMetrics | None] = ContextVar(
    "request_metrics", default=None
)


def observe(name: str, value: float = 1.0) -> None:
    """Accumulate a fixed-name counter or elapsed milliseconds, including threads."""
    request = current_request.get()
    if request is not None:
        with request.lock:
            request.values[name] = request.values.get(name, 0) + value


def first_token(*, text: bool) -> None:
    """Record time to first model token and first visible text independently."""
    request = current_request.get()
    if request is not None:
        elapsed = (time.monotonic() - request.started) * 1000
        with request.lock:
            request.values.setdefault("first_token_ms", elapsed)
            if text:
                request.values.setdefault("first_text_ms", elapsed)


@asynccontextmanager
async def resource_slot(name: str) -> AsyncIterator[None]:
    """Limit concurrent invocations across requests in the same worker."""
    request = current_request.get()
    if request is None:
        yield
        return
    start = time.monotonic()
    async with request.slots[name]:
        observe(f"{name}_wait_ms", (time.monotonic() - start) * 1000)
        yield
