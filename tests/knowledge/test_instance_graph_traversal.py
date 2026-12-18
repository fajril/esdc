"""Public adapter contracts, exercised on temporary registry snapshots."""

import asyncio
import sqlite3
import sys
from concurrent.futures import ThreadPoolExecutor
from statistics import median
from time import perf_counter
from unittest.mock import Mock

import pytest

from esdc.chat.domain_knowledge import instance_graph
from esdc.chat.domain_knowledge.instance_graph import InstanceGraphManager
from esdc.configs import Config
from esdc.knowledge.freshness import compute_knowledge_basis, mark_knowledge_current
from esdc.knowledge.publication import knowledge_revision
from esdc.knowledge.store import Edge, KnowledgeStore

from .conftest import POD_DURI, POD_DURI_REV1, PROJECT_DURI


@pytest.fixture
def graph(sqlite_conn, tmp_path, monkeypatch):
    opts = {**Config.get_iris_config(), "graph_backend": "sqlite"}
    monkeypatch.setattr(Config, "get_iris_config", lambda: opts)
    store = KnowledgeStore(sqlite_conn)
    store.ensure_tables()
    store.upsert_edges(
        [
            Edge(
                "document",
                "DOC-A",
                "ABOUT_POD",
                "pod",
                POD_DURI,
                method="manual",
                evidence="page 3",
                valid_from="2020-01-01",
                valid_to="2021-01-01",
                evidence_date="2019-12-20",
                properties_json='{"page":3}',
            ),
            Edge(
                "document",
                "DOC-A",
                "ABOUT_POD",
                "pod",
                POD_DURI,
                method="extract",
                confidence=0.7,
                evidence="page 7",
                valid_from="2021-01-01",
                time_status="known",
                properties_json="[1]",
            ),
            Edge(
                "pod",
                POD_DURI,
                "HAS_PROJECT",
                "project",
                PROJECT_DURI,
                method="registry",
            ),
            Edge(
                "project", PROJECT_DURI, "IN_FIELD", "field", "Duri", method="snapshot"
            ),
            Edge(
                "pod",
                POD_DURI_REV1,
                "REVISES",
                "pod",
                POD_DURI,
                method="registry",
                valid_from="2022-01-01",
                time_status="known",
            ),
            Edge("pod", POD_DURI, "REVISES", "pod", POD_DURI_REV1, method="cycle"),
        ]
    )
    mgr = InstanceGraphManager(tmp_path / "esdc.sqlite")
    try:
        yield mgr, opts
    finally:
        mgr.close()


@pytest.mark.parametrize("backend", ["sqlite", "ladybug", "shadow"])
def test_cancel_during_projection_discards_partial_graph(graph, monkeypatch, backend):
    if backend != "sqlite":
        pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = backend

    def cancel():
        if mgr._sql is not None or mgr._conn is not None:
            raise asyncio.CancelledError

    with monkeypatch.context() as patch:
        patch.setattr(instance_graph, "check_cancelled", cancel)
        with pytest.raises(asyncio.CancelledError):
            mgr.find(POD_DURI)
    assert not mgr._built and not mgr._available
    assert mgr._conn is None and mgr._db is None and mgr._sql is None
    assert mgr.find(POD_DURI)[0]["entity_id"] == POD_DURI


@pytest.mark.parametrize("backend", ["sqlite", "ladybug", "shadow"])
def test_temporal_supports_and_cycles(graph, backend):
    if backend != "sqlite":
        pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = backend

    def lookup(day):
        return mgr.traverse("document", "DOC-A", as_of=day)

    before = lookup("2019-12-31")
    assert not before["paths"]
    assert before["status"] == "no_results"
    assert len(lookup(None)["sources"]) == 2
    first = lookup("2020-01-01")["sources"][0]
    assert first["doc_id"] == "DOC-A"
    assert first["evidence_date"] == "2019-12-20"
    assert first["evidence"] == "page 3"
    assert first["observed_at"]
    second = lookup("2021-01-01")["sources"][0]
    assert second["evidence"] == "page 7"
    assert second["properties_json"] is None and second["properties_invalid"]
    assert second["confidence"] == 0.7
    assert (
        mgr.traverse("project", PROJECT_DURI, as_of="2020-01-01")["status"]
        == "time_unknown"
    )
    result = mgr.traverse(
        "pod", POD_DURI, relation_types=["REVISES"], direction="inbound", depth=3
    )
    assert len(result["paths"]) == 1
    edge = result["paths"][0]["edges"][0]
    assert edge["direction"] == "inbound" and edge["src_id"] == POD_DURI_REV1
    assert mgr.find(POD_DURI_REV1)[0]["entity_id"] == POD_DURI_REV1


@pytest.mark.parametrize("backend", ["sqlite", "ladybug"])
def test_full_adapter_cold_and_warm(graph, backend):
    if backend == "ladybug":
        pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = backend
    times = []
    for _ in range(11):
        start = perf_counter()
        result = mgr.traverse("document", "DOC-A", direction="outbound", depth=3)
        times.append((perf_counter() - start) * 1000)
        assert result["paths"][-1]["depth"] == 3
    print(f"{backend} cold={times[0]:.2f}ms warm_median={median(times[1:]):.2f}ms")


@pytest.mark.parametrize("backend", ["sqlite", "ladybug", "shadow"])
def test_same_alias_keeps_candidates_and_exact_id_selects_one(
    graph, sqlite_conn, backend
):
    if backend != "sqlite":
        pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = backend
    sqlite_conn.execute(
        "UPDATE m_pod SET pod_name='POD Alpha' WHERE pod_id IN (?,?)",
        (POD_DURI, POD_DURI_REV1),
    )
    assert mark_knowledge_current(sqlite_conn, compute_knowledge_basis(sqlite_conn))
    sqlite_conn.commit()
    hits = mgr.find("ＰＯＤ---ＡＬＰＨＡ", entity_type="pod", top_k=2)
    assert [h["entity_id"] for h in hits] == [POD_DURI, POD_DURI_REV1]
    assert mgr.find(POD_DURI_REV1, top_k=1)[0]["entity_id"] == POD_DURI_REV1
    sqlite_conn.execute(
        "UPDATE m_pod SET pod_name='Alpha POD' WHERE pod_id=?", (POD_DURI_REV1,)
    )
    assert mark_knowledge_current(sqlite_conn, compute_knowledge_basis(sqlite_conn))
    sqlite_conn.commit()
    # Identical terms in a different order tie under BM25. The complete name
    # must still win with just one slot, even after a projection rebuild.
    top = mgr.find("Alpha POD", entity_type="pod", top_k=1)
    assert top[0]["entity_id"] == POD_DURI_REV1
    original = mgr.find("POD Alpha", entity_type="pod", top_k=1)
    assert original[0]["entity_id"] == POD_DURI


def test_shadow_failure_leaves_ladybug_available(graph, monkeypatch):
    pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = "shadow"
    monkeypatch.setattr(mgr, "_project_sqlite", Mock(side_effect=RuntimeError))
    assert mgr.traverse("document", "DOC-A")["paths"]
    assert mgr.find("Steamflood")
    assert mgr.neighbors("document", "DOC-A")


def test_neighbors_keep_stable_endpoint_order(graph, monkeypatch):
    pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = "ladybug"
    assert mgr.is_available()
    original = mgr._execute_cypher

    def reversed_projects(statement, parameters=None):
        if "HAS_PROJECT" in statement:
            return [["p2", "A"], ["p1", "Z"]]
        return original(statement, parameters)

    monkeypatch.setattr(mgr, "_execute_cypher", reversed_projects)
    projects = mgr.neighbors("pod", POD_DURI)["HAS_PROJECT"]
    assert [r["entity_id"] for r in projects] == ["p1", "p2"]


def test_projection_batches_keep_quoted_names_and_nullable_dates(graph, sqlite_conn):
    pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = "ladybug"
    edges = [
        Edge(
            "project",
            PROJECT_DURI,
            "IN_FIELD",
            "field",
            f"Area '{i}' 🌊\\",
            method="registry",
            valid_from="2025-01-01" if i % 2 else None,
        )
        for i in range(513)
    ]
    KnowledgeStore(sqlite_conn).upsert_edges(edges)
    rows = mgr.query(
        "MATCH (:Project)-[r:IN_FIELD]->(f:Field) "
        "RETURN f.name AS field, r.valid_from AS start_day"
    )
    expected = {e.dst_id: e.valid_from for e in edges}
    assert {r["field"]: r["start_day"] for r in rows} == {"Duri": None, **expected}


def test_sqlite_lazy_cypher_projection(graph):
    pytest.importorskip("ladybug")
    mgr, _ = graph
    assert mgr.is_available() and mgr._conn is None
    assert mgr.query("MATCH (p:Project) RETURN p.project_id") == [
        {"p.project_id": PROJECT_DURI}
    ]
    assert mgr.find(PROJECT_DURI)[0]["name"] == "Duri Steamflood"


def test_shadow_parity_rollback_and_concurrency(graph, monkeypatch):
    pytest.importorskip("ladybug")
    mgr, opts = graph

    def paths(depth):
        return mgr.traverse("document", "DOC-A", direction="out", depth=depth)

    expected = [paths(n) for n in range(1, 4)]
    assert any(p["nodes"][-1]["entity_id"] == "Duri" for p in expected[2]["paths"])
    assert mgr.traverse("document", "DOC-A", depth=3, limit=1)["truncated"]
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(paths, [1, 2, 3] * 2)) == expected * 2
    neighbors = mgr.neighbors("pod", POD_DURI)
    opts["graph_backend"] = "shadow"
    log = Mock()
    monkeypatch.setattr(instance_graph, "logger", log)
    assert [paths(n) for n in range(1, 4)] == expected
    assert mgr.neighbors("pod", POD_DURI) == neighbors
    log.warning.assert_not_called()
    assert mgr._sql_search
    monkeypatch.setattr(mgr._sql_search, "find", lambda *_: [])
    hits = mgr.find("Duri")
    assert hits and "identity" in log.warning.call_args.args
    opts["graph_backend"] = "ladybug"
    assert mgr.find("Duri") == hits
    assert mgr._sql is None


def test_sqlite_no_ladybug_or_fts(graph, monkeypatch):
    mgr, _ = graph
    monkeypatch.setitem(sys.modules, "ladybug", None)
    connect = sqlite3.connect

    def no_fts(*args, **kwargs):
        db = connect(*args, **kwargs)
        if args[0] == ":memory:":
            db.set_authorizer(
                lambda code, *_: (
                    sqlite3.SQLITE_DENY
                    if code == sqlite3.SQLITE_CREATE_VTABLE
                    else sqlite3.SQLITE_OK
                )
            )
        return db

    monkeypatch.setattr(sqlite3, "connect", no_fts)
    assert mgr.find(PROJECT_DURI)[0]["name"] == "Duri Steamflood"
    assert mgr.find("PoD--I duri")[0]["entity_id"] == POD_DURI
    assert mgr.find("Steamflood")[0]["entity_id"] == PROJECT_DURI
    assert mgr.find("Steamflood\ud800")[0]["entity_id"] == PROJECT_DURI
    assert mgr._sql_search.offline
    assert mgr.query("MATCH (n) RETURN n") == []
    assert not mgr.traverse("pod", "' OR 1=1 --")["paths"]


def test_shadow_compares_projection_before_evidence_selection(graph, monkeypatch):
    pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = "shadow"
    original = mgr._execute_cypher

    def missing_date(statement, parameters=None):
        rows = original(statement, parameters)
        if "target_id" in statement:
            for row in rows:
                row[2] = None
        return rows

    monkeypatch.setattr(mgr, "_execute_cypher", missing_date)
    log = Mock()
    monkeypatch.setattr(instance_graph, "logger", log)
    assert mgr.traverse("document", "DOC-A")["sources"][0]["valid_from"] == "2020-01-01"
    assert "valid_from" in log.warning.call_args.args


def test_sqlite_limits_and_invalidation(graph, sqlite_conn):
    mgr, _ = graph
    assert mgr.find("Steamflood")[0]["entity_id"] == PROJECT_DURI
    KnowledgeStore(sqlite_conn).upsert_edges(
        [
            Edge(
                "project", PROJECT_DURI, "IN_FIELD", "field", f"area-{i}", method="test"
            )
            for i in range(120)
        ]
    )
    result = mgr.traverse("project", PROJECT_DURI, limit=150)
    assert result["truncated"] and len(result["paths"]) == 99
    sqlite_conn.execute("DELETE FROM pod_knowledge_state")
    sqlite_conn.commit()
    assert mgr.traverse("project", PROJECT_DURI)["status"] == "stale"
    assert not mgr.find("Steamflood")
    assert mgr._sql is None


@pytest.mark.parametrize("backend", ["sqlite", "shadow", "ladybug"])
def test_forced_publication_same_basis_replaces_cached_evidence(
    graph, sqlite_conn, backend
):
    if backend != "sqlite":
        pytest.importorskip("ladybug")
    mgr, opts = graph
    opts["graph_backend"] = backend
    before = knowledge_revision(sqlite_conn)
    assert before and len(mgr.traverse("document", "DOC-A")["sources"]) == 2
    basis = mgr._build_markers[:3]
    store = KnowledgeStore(sqlite_conn)
    store.delete_doc_edges("DOC-A", method="manual", commit=False)
    # Other readers must still see the previous publication until commit.
    assert len(mgr.traverse("document", "DOC-A")["sources"]) == 2
    sqlite_conn.commit()
    assert knowledge_revision(sqlite_conn) != before
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda _: mgr.traverse("document", "DOC-A"), range(2)))
    for result in results:
        assert [s["evidence"] for s in result["sources"]] == ["page 7"]
    assert mgr._build_markers[:3] == basis
    sqlite_conn.execute("DELETE FROM knowledge_revision")
    sqlite_conn.commit()
    assert mgr.traverse("document", "DOC-A")["status"] == "stale"
    assert not mgr.find("Duri")


def test_forced_publication_during_build_retries_snapshot(
    graph, sqlite_conn, monkeypatch
):
    mgr, _ = graph
    project = mgr._project_sqlite
    attempts = []

    def publish(snapshot):
        project(snapshot)
        attempts.append(len(snapshot.evidence))
        if len(attempts) == 1:
            KnowledgeStore(sqlite_conn).delete_doc_edges("DOC-A", method="manual")

    monkeypatch.setattr(mgr, "_project_sqlite", publish)
    result = mgr.traverse("document", "DOC-A")
    assert [s["evidence"] for s in result["sources"]] == ["page 7"]
    assert len(attempts) == 2
    assert attempts[1] == attempts[0] - 1


@pytest.mark.parametrize(
    "bad",
    [
        {"as_of": "2024-02-30"},
        {"as_of": "20240201"},
        {"direction": "other"},
        {"depth": 4},
        {"limit": False},
        {"relation_types": ["UNKNOWN"]},
    ],
)
def test_validate_before_opening(graph, bad):
    mgr, _ = graph
    with pytest.raises(ValueError):
        mgr.traverse("project", PROJECT_DURI, **bad)
    assert not mgr._built
