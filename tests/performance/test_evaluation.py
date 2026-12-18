"""Measure synthetic navigation with a disposable SQLite index."""

import json
import sqlite3
import sys
from concurrent.futures import CancelledError
from contextlib import closing

import pytest

from esdc.configs import Config
from esdc.corpus.document_index import backfill_document_index
from esdc.corpus.evaluate import (
    AnswerReport,
    ClassReport,
    Metric,
    Trial,
    native_navigation,
)
from tests.performance.benchmark_evaluation import (
    answer_limits,
    benchmark,
    retrieval_regressions,
    service_limits,
    source_sha,
    threshold,
)


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX peak RSS")
def test_navigation_benchmark(tmp_path, monkeypatch, record_property):
    monkeypatch.setattr(
        Config, "get_iris_config", lambda: {"document_navigation": True}
    )
    path = tmp_path / "synthetic.sqlite"
    pages = [
        "<!-- page 1: native -->\n" + "a" * 25000 + "\n",
        "<!-- page 2: native -->\n# Revisi\nTarget sumur: 4.\n",
    ]
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(
            "CREATE TABLE documents(doc_id TEXT PRIMARY KEY, markdown, file_name, page_count)"
        )
        conn.execute(
            "INSERT INTO documents VALUES ('d', ?, 'd.pdf', 2)", ("".join(pages),)
        )
        conn.commit()
        navigate = native_navigation(conn)

        def index():
            initial = path.stat().st_size
            assert backfill_document_index(conn, dry_run=False)["indexed"] == 1
            return path.stat().st_size - initial

        def query(text):
            result = navigate(text, "d")
            assert result["status"] == "success"
            assert result["sources"][-1]["end_page"] == 2

        result = benchmark(
            [{"id": "q1", "query": "Target sumur"}],
            {"d": pages},
            index,
            query,
            sha=source_sha(),
            model="none",
            prompt="literal-v1",
            seed=42,
            repeats=3,
        )
        record_property("native", json.dumps(result))
        assert result["successful"] == 3
        assert result["p95_ms"] >= result["p50_ms"] > 0
        assert result["index_bytes"] > 0 and result["peak_rss_bytes"] > 0
        assert result["cost"] is None
        assert service_limits(result, result, long=True) is None


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX peak RSS")
def test_usage_and_incomplete_runs():
    def run(request):
        return benchmark(
            [{"id": "q", "query": "q"}],
            {"d": ["first", "second"]},
            lambda: 0,
            request,
            sha="fixture",
            model="fixed-v1",
            prompt="fixed-v1",
            seed=1,
            repeats=2,
        )

    result = run(
        lambda _: {"input_tokens": 8, "output_tokens": 2, "calls": 1, "cost": 0.01}
    )
    assert result["calls_per_document"] == 1
    assert result["tokens_per_answer"] == 10
    assert result["cost_per_1000_pages"] == 5
    assert service_limits(result, result, long=True)
    assert not service_limits(result, result | {"tokens_per_answer": 13}, long=True)
    assert not service_limits(result, result | {"p95_ms": result["p95_ms"] * 1.2})
    failures = iter([CancelledError, TimeoutError])

    def fail(_):
        raise next(failures)

    partial = run(fail)
    assert partial["timeouts"] == partial["cancelled"] == 1
    assert service_limits(result, partial) is None


def test_comparison_guards():
    assert threshold(Metric()) == "not_evaluated"
    assert threshold(Metric(10, 10)) == "inconclusive"
    assert threshold(Metric(100, 100)) == "pass"
    assert threshold(Metric(10, 100)) == "fail"
    a = Trial(retrieval={"lookup": ClassReport(n_positive=100, pass_at={5: 1})})
    b = Trial(retrieval={"lookup": ClassReport(n_positive=100, pass_at={5: 0.99})})
    assert not retrieval_regressions(a, b)
    b.retrieval["lookup"].pass_at[5] = 0.98
    assert retrieval_regressions(a, b) == [("lookup", "pass_at", 5)]
    rows = [{"id": str(i), "class": "long"} for i in range(100)]
    assert answer_limits(rows, a, b) == {"status": "incomplete"}
    a.outcomes = {row["id"]: False for row in rows}
    b.outcomes = {row["id"]: i < 50 for i, row in enumerate(rows)}
    b.answers = {"long": AnswerReport(grounded=Metric(50, 100))}
    score = answer_limits(rows, a, b)["long"]
    assert isinstance(score, dict) and score["grounded"] == "pass"
