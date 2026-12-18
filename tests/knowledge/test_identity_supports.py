"""Provenance-sensitive identity and temporal reconciliation."""

import sqlite3
from datetime import date

import pytest

from esdc.corpus.pod_matcher import PodMatcher
from esdc.knowledge.freshness import invalidate_knowledge_after_dependency_change
from esdc.knowledge.linker import LinkReport, _revision_edges, run_deterministic_linking
from esdc.knowledge.store import Edge, KnowledgeStore
from tests.knowledge.conftest import (
    POD_DURI_REV1,
    POD_KAMPUNG,
    PROJECT_DURI,
    _issue_pod,
)


def test_normalized_ambiguity_and_conflicting_signals():
    db = sqlite3.connect(":memory:")
    db.execute("CREATE TABLE m_pod(pod_id,pod_name,pod_letter_num,is_latest)")
    db.executemany(
        "INSERT INTO m_pod VALUES(?,?,?,?)",
        [
            ("a", "Alpha", "001 / XY", 1),
            ("b", "Beta", "002/XY", 1),
            ("c", "Previous", "001/XY", 0),
            (None, "Placeholder", "001/XY", 1),
        ],
    )
    matcher = PodMatcher(db)
    assert matcher.resolve_exact("001/xy", "Beta") == (None, "letter_name_conflict")
    assert matcher.resolve_exact("001/xy", "Alpha") == ("a", "letter_num_exact")
    assert matcher.resolve_exact("003/xy") == (None, None)
    db.execute("INSERT INTO m_pod VALUES('d','Other','001/XY',1)")
    assert PodMatcher(db).resolve_exact("001/xy") == (None, "letter_num_ambiguous")
    db.close()


def test_sources_reconcile_independently_and_keep_history(sqlite_conn, duck_conn):
    db = sqlite_conn
    store = KnowledgeStore(db, allow_stale=True)
    store.ensure_tables()
    db.execute(
        "INSERT INTO pod_document(pod_id_seq,doc_id) SELECT pod_id_seq,'DOC-A' "
        "FROM m_pod WHERE pod_id=?",
        (POD_DURI_REV1,),
    )
    db.execute(
        "UPDATE documents SET project_name='Duri Steamflood' WHERE doc_id='DOC-A'"
    )

    def link():
        return run_deterministic_linking(db, duck_conn, store)

    assert link().supports_added > 0
    assert link().support_changes == {}
    db.execute("UPDATE documents SET doc_date='2022-04-01' WHERE doc_id='DOC-A'")
    changes = link().support_changes
    assert changes["pod_document/pod_document_explicit"]["updated"] == 1
    db.execute("UPDATE documents SET doc_date='2022-03-01' WHERE doc_id='DOC-A'")
    link()
    assert any(
        e.rel == "ABOUT_PROJECT" and e.dst_id == PROJECT_DURI
        for e in store.edges_for("document", "DOC-A")
    )
    rows = db.execute(
        "SELECT method,evidence_date,time_status,edge_id FROM kg_edge_evidence "
        "WHERE src_id='DOC-A' AND rel='ABOUT_POD' AND retired_at IS NULL"
    ).fetchall()
    assert {r[0] for r in rows} == {
        "pod_document_explicit",
        "letter_num_exact",
        "pod_name_exact_unique",
    }
    assert len({r[3] for r in rows}) == 1
    assert {(r[1], r[2]) for r in rows} == {("2022-03-01", "unknown")}
    db.execute(
        "UPDATE documents SET pod_name=NULL,doc_number=NULL,project_name=NULL,"
        "field_name=NULL,wk_name=NULL WHERE doc_id='DOC-A'"
    )
    assert link().supports_removed >= 5
    assert [e.method for e in store.edges_for("document", "DOC-A")] == [
        "pod_document_explicit"
    ]
    store.upsert_edges(
        [
            Edge(
                "document",
                "DOC-A",
                "ABOUT_POD",
                "pod",
                POD_DURI_REV1,
                method="manual",
                valid_from="2020-01-01",
                valid_to=end,
            )
            for end in ("2021-01-01", "2022-01-01")
        ]
    )
    db.execute("DELETE FROM pod_document WHERE doc_id='DOC-A'")
    invalidate_knowledge_after_dependency_change(db, actor="test")
    db.commit()
    link()
    assert [e.method for e in store.edges_for("document", "DOC-A")] == ["manual"]
    assert (
        db.execute(
            "SELECT count(*) FROM kg_edge_evidence WHERE method='manual' "
            "AND retired_at IS NULL AND time_status='known'"
        ).fetchone()[0]
        == 2
    )
    assert (
        db.execute(
            "SELECT count(*) FROM kg_edge_evidence WHERE method='pod_document_explicit' "
            "AND retired_at IS NOT NULL"
        ).fetchone()[0]
        == 3
    )
    with pytest.raises(ValueError, match="interval"):
        store.upsert_edges(
            [
                Edge(
                    "pod",
                    "a",
                    "REVISES",
                    "pod",
                    "b",
                    valid_from="2023-01-01",
                    valid_to="2022-01-01",
                )
            ]
        )
    db.rollback()


def test_reconcile_rollback_and_proposal_decisions(sqlite_conn, duck_conn):
    db = sqlite_conn
    store = KnowledgeStore(db)
    store.ensure_tables()
    run_deterministic_linking(db, duck_conn, store)
    store.bump_proposal("relation_type", "example", "DOC-A")
    db.execute("UPDATE kg_proposal SET status='rejected'")
    db.commit()
    revision = db.execute("SELECT revision FROM knowledge_revision").fetchone()[0]
    db.execute("UPDATE documents SET field_name=NULL")
    invalidate_knowledge_after_dependency_change(db, actor="test")
    assert not db.execute("SELECT 1 FROM kg_edge").fetchone()
    assert db.execute("SELECT status FROM kg_proposal").fetchone()[0] == "rejected"
    assert (
        db.execute("SELECT revision FROM knowledge_revision").fetchone()[0] != revision
    )
    db.rollback()
    assert (
        db.execute("SELECT revision FROM knowledge_revision").fetchone()[0] == revision
    )
    assert store.edges_for("document", "DOC-A")


def test_same_day_pointer_has_no_proven_historical_order(sqlite_conn):
    conn = sqlite_conn
    store = KnowledgeStore(conn, allow_stale=True)
    store.ensure_tables()
    successor = _issue_pod(
        conn,
        approval_date=date(2020, 1, 1),
        daily_slot=5,
        rev_num=1,
        pod_name="Same day",
        pod_letter_num="SAME-DAY",
    )
    with pytest.raises(sqlite3.IntegrityError, match="later POD"):
        conn.execute(
            "UPDATE m_pod SET superseded_by=?,is_latest=0 WHERE pod_id=?",
            (successor, POD_KAMPUNG),
        )
    # Exercise defensive handling independently of the current write constraint.
    old = conn.execute("SELECT * FROM m_pod WHERE pod_id=?", (POD_KAMPUNG,)).fetchone()
    new = conn.execute(
        "SELECT * FROM m_pod WHERE pod_id_seq=?", (successor,)
    ).fetchone()
    report = LinkReport()
    store.upsert_edges(_revision_edges(old, new, report))
    assert {
        "type": "revision",
        "id": POD_KAMPUNG,
        "reason": "order_unknown",
    } in report.unresolved
    rows = conn.execute(
        "SELECT rel,valid_from,time_status,evidence_date FROM "
        "kg_edge_evidence WHERE dst_id=? AND rel IN ('REVISES','SUPERSEDES')",
        (POD_KAMPUNG,),
    )
    assert {tuple(r) for r in rows} == {
        (rel, None, "unknown", "2020-01-01") for rel in ("REVISES", "SUPERSEDES")
    }
