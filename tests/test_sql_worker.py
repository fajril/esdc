"""SQL worker admission, interrupt races and DuckDB lock release."""

import asyncio
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import duckdb
import pytest

from esdc import sql_worker
from esdc.dbmanager import get_duckdb_connection
from esdc.metrics import RequestMetrics, current_request
from esdc.sql_worker import check_cancelled, run_sql_worker


@pytest.mark.parametrize(
    ("value", "expected"),
    [(None, 4), ("1", 1), ("8", 8), ("16", 16), ("0", 4), ("17", 4), ("x", 4)],
)
def test_sql_worker_count(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("ESDC_SQL_WORKERS", raising=False)
    else:
        monkeypatch.setenv("ESDC_SQL_WORKERS", value)
    assert sql_worker._worker_count() == expected


async def _wait(event: threading.Event):
    assert await asyncio.to_thread(event.wait, 5), "worker did not reach expected stage"


async def test_concurrent_readers_have_private_connections_and_metrics(tmp_path):
    db = tmp_path / "workers.db"
    duckdb.connect(str(db)).close()
    ready = threading.Barrier(2, timeout=5)
    loop_thread = threading.get_ident()

    def work():
        conn = get_duckdb_connection(db)
        ready.wait()
        assert threading.get_ident() != loop_thread
        with pytest.raises(duckdb.Error, match="read-only"):
            conn.execute("CREATE TABLE t(x INT)")
        assert conn.execute("SELECT 1").fetchone() == (1,)
        return conn  # Leave cleanup to the worker.

    async def run():
        metrics = RequestMetrics(time.monotonic(), {})
        token = current_request.set(metrics)
        try:
            conn = await run_sql_worker(work, timeout=10)
        finally:
            current_request.reset(token)
        assert metrics.values["sql_queue_ms"] >= 0
        assert metrics.values["db_connect_ms"] > 0
        return conn

    first, second = await asyncio.gather(run(), run())
    assert first is not second
    for conn in (first, second):
        with pytest.raises(duckdb.ConnectionException):
            conn.execute("SELECT 1")
    duckdb.connect(str(db)).close()


@pytest.mark.skipif(os.name == "nt", reason="Windows locks open database files")
async def test_replacement_blocks_fresh_worker_until_last_reader_closes(tmp_path):
    db = tmp_path / "live.db"
    replacement = tmp_path / "replacement.db"
    for path, value in [(db, "old"), (replacement, "new")]:
        with duckdb.connect(str(path)) as writer:
            writer.execute("CREATE TABLE items AS SELECT ? AS val", [value])

    def read():
        with get_duckdb_connection(db) as conn:
            return conn.execute("SELECT val FROM items").fetchone()

    with get_duckdb_connection(db) as first:
        with get_duckdb_connection(db) as second:
            assert await run_sql_worker(read, timeout=5) == ("old",)
            os.replace(replacement, db)
            with pytest.raises(duckdb.IOException, match="replaced"):
                await run_sql_worker(read, timeout=5)
            assert second.execute("SELECT val FROM items").fetchone() == ("old",)
        with pytest.raises(duckdb.IOException, match="replaced"):
            await run_sql_worker(read, timeout=5)
        assert first.execute("SELECT val FROM items").fetchone() == ("old",)
    # Closed objects are still referenced here; explicit close releases the pin.
    assert await run_sql_worker(read, timeout=5) == ("new",)


async def test_worker_exception_closes_readers_and_propagates(tmp_path):
    db = tmp_path / "error.db"
    duckdb.connect(str(db)).close()

    def work():
        get_duckdb_connection(db)
        raise ValueError("bad query")

    with pytest.raises(ValueError, match="bad query"):
        await run_sql_worker(work, timeout=5)
    duckdb.connect(str(db)).close()


async def test_cancellation_interrupts_real_duckdb_and_releases_writer(tmp_path):
    db = tmp_path / "cancel.db"
    duckdb.connect(str(db)).close()
    started = threading.Event()
    interrupted = threading.Event()
    closed = threading.Event()

    def work():
        with get_duckdb_connection(db) as conn:
            started.set()
            try:
                conn.execute("SELECT sum(sin(i)) FROM range(1000000000) t(i)")
            except duckdb.InterruptException:
                interrupted.set()
        closed.set()

    task = asyncio.create_task(run_sql_worker(work, timeout=10))
    await _wait(started)
    await asyncio.sleep(0.02)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _wait(closed)
    assert interrupted.is_set()
    with duckdb.connect(str(db)) as writer:
        writer.execute("CREATE TABLE after_cancel (x INT)")


async def test_timeout_during_load_interrupts_and_closes_in_worker(mocker):
    opened = threading.Event()
    interrupted = threading.Event()
    conn = mocker.Mock()
    threads = []

    def execute(sql):
        threads.append(threading.get_ident())
        assert sql == "LOAD vss"
        opened.set()
        assert interrupted.wait(5)
        raise duckdb.InterruptException("stopped")

    conn.execute.side_effect = execute
    conn.close.side_effect = lambda: threads.append(threading.get_ident())
    conn.interrupt.side_effect = interrupted.set
    mocker.patch("duckdb.connect", return_value=conn)
    with pytest.raises(asyncio.TimeoutError):
        await run_sql_worker(lambda: get_duckdb_connection("test.db"), timeout=0.15)
    assert opened.is_set() and interrupted.is_set()
    conn.close.assert_called_once()
    assert threads[0] == threads[1] != threading.get_ident()


async def test_cancel_waits_for_interrupted_reader_to_finish_closing(mocker):
    started = threading.Event()
    interrupted = threading.Event()
    closed = threading.Event()
    conn = mocker.Mock()

    def execute(sql):
        if sql == "SELECT slow":
            started.set()
            assert interrupted.wait(5)
        return conn

    def close():
        # Simulate a busy worker releasing the native file lock.
        time.sleep(0.15)
        closed.set()

    conn.execute.side_effect = execute
    conn.interrupt.side_effect = interrupted.set
    conn.close.side_effect = close
    mocker.patch("duckdb.connect", return_value=conn)
    task = asyncio.create_task(
        run_sql_worker(
            lambda: get_duckdb_connection("test.db").execute("SELECT slow"), timeout=5
        )
    )
    await _wait(started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert closed.is_set()
    conn.close.assert_called_once()


@pytest.mark.parametrize("stage", ["opening", "closing"])
async def test_cancellation_during_open_or_close_never_races_interrupt(stage, mocker):
    paused = threading.Event()
    resume = threading.Event()
    closed = threading.Event()
    conn = mocker.Mock()

    def connect(*args, **kwargs):
        if stage == "opening":
            paused.set()
            assert resume.wait(5)
        return conn

    def close():
        if stage == "closing":
            paused.set()
            assert resume.wait(5)
        closed.set()

    conn.close.side_effect = close
    mocker.patch("duckdb.connect", side_effect=connect)
    task = asyncio.create_task(
        run_sql_worker(lambda: get_duckdb_connection("test.db").close(), timeout=5)
    )
    try:
        await _wait(paused)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        resume.set()
    await _wait(closed)
    if stage == "opening":
        conn.execute.assert_not_called()
    conn.interrupt.assert_not_called()
    conn.close.assert_called_once()


async def test_lost_interrupt_at_statement_start_is_retried(mocker):
    started = threading.Event()
    stopped = threading.Event()
    conn = mocker.Mock()

    def execute(sql):
        if sql == "SELECT slow":
            started.set()
            assert stopped.wait(5)
        return conn

    def interrupt():
        # Simulate the driver clearing an interrupt just as execute starts.
        if conn.interrupt.call_count > 1:
            stopped.set()

    conn.execute.side_effect = execute
    conn.interrupt.side_effect = interrupt
    mocker.patch("duckdb.connect", return_value=conn)
    task = asyncio.create_task(
        run_sql_worker(
            lambda: get_duckdb_connection("test.db").execute("SELECT slow"), timeout=5
        )
    )
    await _wait(started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert stopped.is_set()
    conn.close.assert_called_once()


async def test_fetch_loop_observes_cancellation_and_next_job_is_clean():
    started = threading.Event()
    stopped = threading.Event()

    def fetch_loop():
        started.set()
        try:
            while True:
                time.sleep(0.001)
                check_cancelled()
        except asyncio.CancelledError:
            stopped.set()
            raise

    check_cancelled()
    task = asyncio.create_task(run_sql_worker(fetch_loop, timeout=5))
    await _wait(started)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    await _wait(stopped)
    check_cancelled()
    await run_sql_worker(check_cancelled, timeout=5)


async def test_bounded_queue_retains_slots_until_cancelled_jobs_stop(monkeypatch):
    started = threading.Event()
    resume = threading.Event()
    uncalled = threading.Event()

    def block():
        started.set()
        assert resume.wait(5)

    with ThreadPoolExecutor(max_workers=1) as executor:
        monkeypatch.setattr(sql_worker, "_executor", executor)
        monkeypatch.setattr(sql_worker, "_slots", threading.BoundedSemaphore(2))
        running = asyncio.create_task(run_sql_worker(block, timeout=5))
        try:
            await _wait(started)
            with pytest.raises(asyncio.TimeoutError):
                await run_sql_worker(uncalled.set, timeout=0.02)
            running.cancel()
            with pytest.raises(asyncio.CancelledError):
                await running
            # One non-interruptible job and one expired but still queued.
            with pytest.raises(asyncio.TimeoutError, match="queue full"):
                await run_sql_worker(uncalled.set, timeout=1)
        finally:
            resume.set()
        # Drain the one-worker executor before checking available capacity.
        await asyncio.wrap_future(executor.submit(lambda: None))
        assert not uncalled.is_set()
        assert await run_sql_worker(lambda: 7, timeout=1) == 7
