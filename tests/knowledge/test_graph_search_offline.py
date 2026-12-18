"""Full-text search is optional for both LadybugDB graphs."""

from concurrent.futures import ThreadPoolExecutor
from math import log
from unittest.mock import Mock

import pytest

from esdc.chat.domain_knowledge.graph_search import GraphSearch, SearchIndex
from esdc.chat.domain_knowledge.instance_graph import InstanceGraphManager
from esdc.chat.domain_knowledge.ksmi_graph_manager import KSMIGraphManager
from esdc.knowledge.freshness import compute_knowledge_basis, mark_knowledge_current
from esdc.knowledge.linker import run_deterministic_linking
from esdc.knowledge.store import KnowledgeStore

lb = pytest.importorskip("ladybug")


@pytest.fixture
def offline(monkeypatch):
    """Force a missing local extension even on machines where FTS is installed."""
    execute = lb.Connection.execute
    loads = []

    def isolated(conn, statement, parameters=None):
        if statement.startswith("INSTALL"):
            pytest.fail("Graph initialization must never download an extension")
        if statement == "LOAD EXTENSION FTS":
            loads.append(statement)
            raise RuntimeError("FTS extension has not been installed")
        if "FTS_INDEX" in statement:
            pytest.fail("Called native FTS after LOAD failed")
        return execute(conn, statement, parameters)

    monkeypatch.setattr(lb.Connection, "execute", isolated)
    return loads


def test_offline_instance_search_traversal_and_rebuild(
    offline, sqlite_conn, duck_conn, tmp_path
):
    store = KnowledgeStore(sqlite_conn)
    store.ensure_tables()
    run_deterministic_linking(sqlite_conn, duck_conn, store)
    sqlite_conn.commit()
    duck_conn.close()
    graph = InstanceGraphManager(tmp_path / "esdc.sqlite", tmp_path / "esdc.duckdb")
    try:
        assert graph.is_available()
        hits = graph.find("Duri", top_k=10)
        assert [r["entity_type"] for r in hits] == [
            "pod",
            "pod",
            "project",
            "field",
            "document",
            "document",
        ]
        assert hits[0]["score"] > hits[1]["score"] > 0
        assert graph.find(" (\"DURI'*)\\\x00\ud800", top_k=10) == hits
        project = graph.find("Duri Steamflood", top_k=1, entity_type="project")
        assert project[0]["name"] == "Duri Steamflood"
        assert graph.find("Rokan", entity_type="working_area")[0]["name"] == "Rokan"
        # The schema only indexes names and document subjects, never IDs or types.
        assert not graph.find("PRJ", entity_type="project")
        assert not graph.find("letter", entity_type="document")
        assert not graph.find("()!**\\\x00")
        assert not graph.find("Duri", top_k=-1)
        assert graph.neighbors("pod", hits[0]["entity_id"])["HAS_PROJECT"]
        assert len(offline) == 1

        graph.close()
        sqlite_conn.execute(
            "UPDATE documents SET subject = 'Ålesund' WHERE doc_id='DOC-A'"
        )
        assert mark_knowledge_current(sqlite_conn, compute_knowledge_basis(sqlite_conn))
        sqlite_conn.commit()
        assert graph.find("ÅLESUND", entity_type="document")[0]["entity_id"] == "DOC-A"
        assert len(graph.find("Duri", entity_type="document")) == 1
        assert len(offline) == 2
    finally:
        graph.close()


def test_offline_ksmi_concurrent_search_and_relationships(offline):
    manager = KSMIGraphManager()
    manager.close()
    try:
        with ThreadPoolExecutor(max_workers=4) as workers:
            batches = list(workers.map(manager.find, ["cadangan"] * 8))
        assert batches[0][0]["code"] == "1. Reserves & GRR"
        assert all(batch == batches[0] for batch in batches)
        assert manager.is_available
        assert manager.find("E3\\", table="ProjectLevel")[0]["code"] == "E3"
        assert manager.find("gross", table="VolumeType")[0]["description"]
        assert manager.find("oil", table="VolumeSubstance")[0]["volume_category"]
        assert manager.find("KSMI", table="KSMIFrameworkNode")[0]["aliases"]
        assert manager.find("E3", table="Invalid'Table") == []
        assert manager.traverse("E3", "CAN_TRANSITION_TO]") == []
        assert manager.traverse("E3'\\", "CAN_TRANSITION_TO") == []
        targets = manager.traverse("E3", "CAN_TRANSITION_TO")
        assert {row["code"] for row in targets} == {"E0", "E2", "E5"}
        assert {row["type"] for row in targets} == {"ProjectLevel"}
        assert manager.traverse_reverse("E3", "HAS_LEVEL")[0]["code"] == "KSMI"
        assert ">>> E3 → E0, E2, E5" in manager.format_reachability("E3")
        assert len(offline) == 1
    finally:
        manager.close()


def test_failed_offline_scan_keeps_traversal_and_other_indexes(
    offline, monkeypatch, caplog
):
    manager = KSMIGraphManager()
    manager.close()
    execute = lb.Connection.execute
    scans = []

    def fail_level_scan(conn, statement, parameters=None):
        if statement.startswith("MATCH (node:ProjectLevel) RETURN"):
            scans.append(statement)
            raise RuntimeError("Sensitive failure detail")
        return execute(conn, statement, parameters)

    monkeypatch.setattr(lb.Connection, "execute", fail_level_scan)
    try:
        assert manager.get_transitions("E3")
        assert not scans
        assert manager.find("private lookup", table="ProjectLevel") == []
        assert len(scans) == 1
        assert "find_error" in caplog.text
        assert "private lookup" not in caplog.text
        assert "Sensitive failure detail" not in caplog.text
        assert manager.find("reserves")[0]["code"] == "1. Reserves & GRR"
        assert {r["to"] for r in manager.get_transitions("E3")} == {"E0", "E2", "E5"}
        assert len(offline) == 1
    finally:
        manager.close()


def test_bm25_uses_only_indexed_properties_and_per_index_statistics():
    def execute(statement):
        if statement == "LOAD EXTENSION FTS":
            raise RuntimeError("offline")
        if statement == "MATCH (node:First) RETURN node.code, node.name, node.extra":
            # Reverse key order deliberately. Both documents have length one.
            return [["B", "duri", "outside"], ["A", "duri", "outside"]]
        if statement == "MATCH (node:Second) RETURN node.code, node.name":
            return [["C", "duri"], ["D", "rokan"]]
        pytest.fail(statement)

    conn = Mock(spec=lb.Connection)
    conn.execute.side_effect = execute
    search = GraphSearch(
        conn,
        {
            "First": SearchIndex("first_fts", ("name",), extra=("extra",)),
            "Second": SearchIndex("second_fts", ("name",)),
        },
    )
    first = search.find("First", "duri", 2)
    assert [row["code"] for row in first] == ["A", "B"]
    assert first[0]["score"] == pytest.approx(log(3 / 2.5))
    assert search.find("Second", "duri", 1)[0]["score"] == pytest.approx(log(3 / 1.5))
    assert not search.find("First", "outside", 1)
    assert not search.find("First", "A", 1)
    assert not search.find("First", "duri", 2**63)
    assert not search.find("First", " " * 4096 + "duri", 1)
    first[0]["name"] = "mutated"
    assert search.find("First", "Duri", 1)[0]["name"] == "duri"
    assert conn.execute.call_count == 3  # one LOAD and one scan per table


def test_native_fts_is_preferred_and_failures_are_isolated_per_index():
    calls = []

    def execute(statement):
        calls.append(statement)
        if statement == "LOAD EXTENSION FTS":
            return []
        if statement.startswith("CALL CREATE_FTS_INDEX"):
            assert "stemmer := 'indonesian'" in statement
            if "'Missing'" in statement:
                raise RuntimeError("Failed to create index")
            return []
        if statement.startswith("CALL QUERY_FTS_INDEX"):
            assert "'duri', top := 1)" in statement
            if "'Broken'" in statement:
                raise RuntimeError("Query unavailable")
            assert "'Working'" in statement
            return [["native", "Duri", 7.25]]
        if statement.startswith(("MATCH (node:Missing)", "MATCH (node:Broken)")):
            return [["offline", "Duri"]]
        pytest.fail(statement)

    conn = Mock(spec=lb.Connection)
    conn.execute.side_effect = execute
    search = GraphSearch(
        conn,
        {
            table: SearchIndex(f"{table}_fts", ("name",))
            for table in ("Working", "Missing", "Broken")
        },
    )
    for _ in range(2):
        for table in ("Missing", "Broken"):
            assert search.find(table, "duri", 1)[0]["code"] == "offline"
        assert search.find("Working", "DURI\\'();*", 1) == [
            {"code": "native", "name": "Duri", "score": 7.25}
        ]
    assert calls[0] == "LOAD EXTENSION FTS"
    assert sum("QUERY_FTS_INDEX('Working'" in stmt for stmt in calls) == 2
    assert sum("QUERY_FTS_INDEX('Broken'" in stmt for stmt in calls) == 1
    assert sum(stmt.startswith("MATCH") for stmt in calls) == 2
