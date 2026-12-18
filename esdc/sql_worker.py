"""Bounded execution and cooperative cancellation of synchronous DuckDB work."""

from __future__ import annotations

import asyncio
import contextvars
import logging
import os
import threading
import time
import weakref
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar, cast

import duckdb

from esdc.metrics import observe

_T = TypeVar("_T")
_MAX_JOBS = 16


def _worker_count() -> int:
    """Read at process startup. CLI writers also import this module."""
    try:
        count = int(os.environ.get("ESDC_SQL_WORKERS", "4"))
        if 1 <= count <= _MAX_JOBS:
            return count
    except ValueError:
        pass
    logging.getLogger(__name__).warning(
        "ESDC_SQL_WORKERS must be between 1 and %s; using 4", _MAX_JOBS
    )
    return 4


class SqlQueueFull(asyncio.TimeoutError):
    """The process has no SQL admission slots left."""


_executor = ThreadPoolExecutor(
    max_workers=_worker_count(), thread_name_prefix="esdc-sql"
)
# Bound submitted jobs across event loops, including items waiting in the
# executor's otherwise unbounded queue. Never block the event loop on admission.
_slots = threading.BoundedSemaphore(_MAX_JOBS)
_local = threading.local()


class _Job:
    def __init__(self, timeout: float) -> None:
        self.submitted = time.monotonic()
        self.deadline = self.submitted + timeout
        self.cancelled = threading.Event()
        self.lock = threading.Lock()
        self.connections: set[_ManagedConnection] = set()

    def run(self, func: Callable[[], _T]) -> _T:
        _local.job = self
        try:
            observe("sql_queue_ms", (time.monotonic() - self.submitted) * 1000)
            check_cancelled()
            return func()
        finally:
            # Close even if the callable failed to do so. Only the worker adds
            # or removes connections, and interrupt() never runs during close.
            for conn in tuple(self.connections):
                try:
                    conn.close()
                except Exception:
                    logging.exception("Failed to close SQL worker connection")
            del _local.job

    def interrupt(self) -> bool:
        """Return whether there's an open DuckDB reader to drain."""
        self.cancelled.set()
        with self.lock:
            if not self.connections:
                return False
            for conn in self.connections:
                try:
                    conn.interrupt()
                except Exception:
                    logging.exception("Failed to interrupt DuckDB query")
        # DuckDB resets the interrupt flag when starting a new statement.
        # Retry if cancellation landed between the last check and execute().
        asyncio.get_running_loop().call_later(0.025, self.interrupt)
        return True


def check_cancelled() -> None:
    """Stop between SQL statements or fetch batches. Safe outside a worker."""
    job: _Job | None = getattr(_local, "job", None)
    if job is not None:
        if job.cancelled.is_set():
            raise asyncio.CancelledError
        if time.monotonic() >= job.deadline:
            raise asyncio.TimeoutError


class _ManagedConnection:
    """Stop interrupts before close and release the file identity after close."""

    def __init__(
        self,
        conn: duckdb.DuckDBPyConnection,
        job: _Job | None,
        after_close: Callable[[], None] | None,
    ) -> None:
        self._conn = conn
        self._job = job
        # A caller dropping its last reference also closes the native handle.
        self._release = weakref.finalize(conn, after_close) if after_close else None
        if job is not None:
            with job.lock:
                job.connections.add(self)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._conn, name)

    def __enter__(self) -> _ManagedConnection:
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def execute(self, *args: Any, **kwargs: Any) -> Any:
        check_cancelled()
        result = self._conn.execute(*args, **kwargs)
        return self if result is self._conn else result

    def close(self) -> None:
        if self._job is not None:
            with self._job.lock:
                if self not in self._job.connections:
                    return
                self._job.connections.remove(self)
        self._conn.close()
        if self._release is not None:
            self._release()


def track_connection(
    conn: duckdb.DuckDBPyConnection, after_close: Callable[[], None] | None = None
) -> duckdb.DuckDBPyConnection:
    """Attach file cleanup and register cancellation only in the owning worker."""
    job: _Job | None = getattr(_local, "job", None)
    if job is None and after_close is None:
        return conn
    return cast(duckdb.DuckDBPyConnection, _ManagedConnection(conn, job, after_close))


async def run_sql_worker(func: Callable[[], _T], timeout: float) -> _T:
    """Run a synchronous callable with a deadline covering queueing and SQL.

    Full queues fail immediately with TimeoutError. On cancellation, allow a
    short grace period for cleanup. A non-interruptible connect or other slow
    operation retains its slot until the worker finishes and closes its readers.
    """
    slots = _slots
    if timeout <= 0:
        raise asyncio.TimeoutError("SQL deadline expired")
    if not slots.acquire(blocking=False):
        observe("sql_queue_full")
        raise SqlQueueFull("SQL worker queue full. Retry later.")

    job = _Job(timeout)
    try:
        work = _executor.submit(contextvars.copy_context().run, job.run, func)
    except BaseException:
        slots.release()
        raise
    work.add_done_callback(lambda _: slots.release())
    result = asyncio.wrap_future(work)
    try:
        # asyncio.wait doesn't cancel the underlying future. Even a timed-out
        # queued item must keep its slot until it has actually been dequeued.
        done, _ = await asyncio.wait([result], timeout=job.deadline - time.monotonic())
        if not done or time.monotonic() >= job.deadline:
            raise asyncio.TimeoutError
        return result.result()
    except (asyncio.TimeoutError, asyncio.CancelledError):
        interrupted = job.interrupt()
        # Discard any late result/error, including DuckDB's InterruptException.
        result.add_done_callback(lambda f: None if f.cancelled() else f.exception())
        if work.running():
            # Under load an interrupted query can take several scheduling
            # cycles to unwind. Allow the worker to close the reader before a
            # subsequent CLI writer competes for its lock. Keep the shorter
            # grace for operations without an interruptible handle.
            done, _ = await asyncio.wait([result], timeout=1 if interrupted else 0.1)
            if not done:
                observe("sql_cleanup_pending")
        raise
