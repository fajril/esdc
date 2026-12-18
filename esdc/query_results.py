"""Bounded DuckDB result handling and sharing of concurrent read-only queries."""

from __future__ import annotations

import asyncio
import contextlib
import json
from collections.abc import Callable, Coroutine
from dataclasses import dataclass
from typing import Any

import duckdb
from langchain_core.tools import StructuredTool

from esdc.metrics import observe
from esdc.sql_worker import SqlQueueFull, check_cancelled, run_sql_worker

MAX_QUERY_ROWS = 50
SQL_TIMEOUT = 30


def fetch_preview(
    cursor: duckdb.DuckDBPyConnection, limit: int = MAX_QUERY_ROWS
) -> tuple[list[tuple[Any, ...]], int]:
    """Keep a preview and count the original query's exact result in one pass.

    Rewriting free-form SQL with a window count can change column names,
    ordering and the meaning of an existing LIMIT/OFFSET. Drain the remaining
    rows in bounded chunks, checking for cancellation between conversions.
    """
    check_cancelled()
    rows = cursor.fetchmany(limit)
    count = len(rows)
    if count == limit:
        while True:
            check_cancelled()
            batch_size = len(cursor.fetchmany(512))
            if not batch_size:
                break
            count += batch_size
    observe("sql_rows", count)
    return rows, count


@dataclass
class _Flight:
    task: asyncio.Task[str]
    waiters: int = 0


# All operations on a given key happen on its owning event loop without an
# intervening await. Entries survive only as long as a caller is waiting.
_flights: dict[tuple[asyncio.AbstractEventLoop, str], _Flight] = {}


async def share_query(
    key: str | None, run: Callable[[], Coroutine[Any, Any, str]]
) -> str:
    """Coalesce identical cacheable reads, cancelling when the last caller leaves."""
    if key is None:
        return await run()
    identity = (asyncio.get_running_loop(), key)
    flight = _flights.get(identity)
    if flight is None:
        flight = _Flight(asyncio.create_task(run()))
        _flights[identity] = flight
    else:
        observe("sql_coalesced")
    flight.waiters += 1
    try:
        return await asyncio.shield(flight.task)
    finally:
        flight.waiters -= 1
        if flight.waiters == 0:
            del _flights[identity]
            if not flight.task.done():
                flight.task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await flight.task


def database_tool(
    name: str, *, timeout: float = SQL_TIMEOUT
) -> Callable[[Callable[..., str]], StructuredTool]:
    """Keep synchronous invoke support, and interrupt active DuckDB work on ainvoke."""

    def decorate(func: Callable[..., str]) -> StructuredTool:
        async def invoke(*args: Any, **kwargs: Any) -> str:
            try:
                return await run_sql_worker(lambda: func(*args, **kwargs), timeout)
            except asyncio.TimeoutError as exc:
                message = (
                    str(exc)
                    if isinstance(exc, SqlQueueFull)
                    else f"Query timed out after {timeout:g} seconds."
                )
                error = {"status": "error", "message": message}
                if name == "Semantic Search":
                    return json.dumps({"remarks": error, "documents": error})
                if name == "Simple Data Query":
                    return json.dumps({"error": message})
                if name == "Entity Resolver":
                    return json.dumps(
                        {
                            "status": "failed",
                            "fallback": "multi_round",
                            "message": message,
                            "query": kwargs.get("query"),
                        }
                    )
                if name in ("Schema Inspector", "Table Lister", "Knowledge Traversal"):
                    return f"Error: {message}"
                return json.dumps(error)

        return StructuredTool.from_function(func=func, name=name, coroutine=invoke)

    return decorate
