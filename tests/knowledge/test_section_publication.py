"""Synthetic regression cases for section extraction and generation boundaries."""

import json
import sqlite3

import pytest

from esdc.knowledge.freshness import (
    compute_knowledge_basis,
    invalidate_knowledge_after_dependency_change,
    knowledge_freshness,
    mark_knowledge_current,
)
from esdc.knowledge.generation import restore_previous_generation
from esdc.knowledge.learn import run_learn
from esdc.knowledge.store import KnowledgeStore
from tests.knowledge.test_learn_v2 import _database


@pytest.fixture
def source(tmp_path, monkeypatch):
    monkeypatch.setattr("esdc.corpus.mirror.refresh_all", lambda *_: None)
    conn = _database(tmp_path / "synthetic.sqlite", current=False)
    conn.execute("PRAGMA journal_mode=WAL")
    yield conn
    conn.close()


def _run(conn, duck, llm, **options):
    return run_learn(
        sqlite_conn=conn, duck_conn=duck, llm_caller=llm, progress=False, **options
    )


def _response(value, quote="Source document text"):
    return json.dumps(
        {
            "entities": [],
            "claims": [
                {
                    "type": "economics",
                    "predicate": "npv",
                    "value": value,
                    "unit": "MUSD",
                    "time": "2024",
                    "revision": "A",
                    "evidence": quote,
                }
            ],
            "unknown_types": [],
        }
    )


def test_oversized_ocr_context_never_displaces_the_source():
    from esdc.knowledge.guideline import build_extraction_prompt, load_guideline
    from esdc.knowledge.sections import segments

    text = "# " + "長" * 9000 + "\n| " + "é" * 14000 + " |\n| --- |\n| 123 |\n"
    guide = load_guideline()
    end = 0
    for part in segments(text, {}, guide, context_tokens=16384, output_tokens=8192):
        assert part.start <= end < part.end
        body = text[part.start : part.end]
        prompt = build_extraction_prompt(guide, {"section_context": part.context}, body)
        assert body in prompt
        assert len(prompt.encode()) + 512 + 8192 <= 16384
        end = part.end
    assert end == len(text)


def test_nested_long_table_and_all_quote_locations(source, duck_conn):
    text = (
        "# Parent\nParent fact\n## First\nFirst fact\n## Second\n"
        "<!-- page 1: native -->\n| NPV (MUSD) | year |\n| --- | --- |\n"
        + "| x | 2024 |\n" * 2300
        + "| 32 | 2024 |\n# Appendix\nNPV 32\nNPV 32\n"
    )
    source.execute("UPDATE documents SET markdown=?", (text,))
    source.commit()
    prompts = []

    def fake(prompt):
        assert not source.in_transaction
        prompts.append(prompt)
        if "| 32 |" in prompt:
            assert "Parent > Second" in prompt
            assert "NPV (MUSD)" in prompt
            assert "page 1" in prompt
            return _response(32, "| 32 |")
        if "NPV 32" in prompt:
            data = json.loads(_response(32, "NPV 32"))
            data["claims"].append({**data["claims"][0], "value": 33})
            data["claims"].append({**data["claims"][0], "time": "2025"})
            data["claims"].append({**data["claims"][0], "evidence": "invented"})
            return json.dumps(data)
        return '{"entities":[],"claims":[],"unknown_types":[]}'

    report = _run(source, duck_conn, fake)
    assert report.docs_processed == 1 and report.claims_rejected == 1
    assert "Parent fact" in prompts[0] and "First fact" not in prompts[0]
    assert "First fact" in prompts[1] and "Second" not in prompts[1]
    claims = KnowledgeStore(source).claims_for_doc("DOC-1")
    assert sorted(c.value for c in claims) == [32, 32, 33]
    assert sorted(len(c.locations) for c in claims) == [2, 2, 3]
    for claim in claims:
        for _, start, end, quote in claim.locations:
            assert text[start:end] == quote and start > 24000
    prompts.clear()
    assert _run(source, duck_conn, fake).docs_skipped == 1
    assert not prompts
    source.execute("UPDATE m_project SET project_name='Renamed'")
    invalidate_knowledge_after_dependency_change(source, actor="test")
    source.commit()
    assert not KnowledgeStore(source).claims_for_doc("DOC-1")
    assert _run(source, duck_conn, fake).docs_processed == 1
    assert not prompts
    assert KnowledgeStore(source).claims_for_doc("DOC-1") == claims
    assert _run(source, duck_conn, fake, model="other").docs_processed == 1
    assert prompts


def test_failed_force_resume_and_snapshot(source, duck_conn, monkeypatch):
    source.execute("UPDATE documents SET markdown='# One\nfact\n# Two\nfact'")
    source.commit()
    assert _run(source, duck_conn, lambda _: _response(1, "fact")).docs_processed == 1
    old_revision = source.execute("SELECT revision FROM knowledge_revision").fetchone()[
        0
    ]
    reader = sqlite3.connect(source.execute("PRAGMA database_list").fetchone()[2])
    reader.execute("BEGIN")
    query = "SELECT value_json FROM kg_claim"
    assert reader.execute(query).fetchone()[0] == "1"
    calls = []

    def flaky(prompt):
        calls.append(prompt)
        if len(calls) == 2:
            raise TimeoutError()
        return _response(2, "fact")

    assert _run(source, duck_conn, flaky, force=True).docs_failed == 1
    assert knowledge_freshness(source).fresh
    assert source.execute(query).fetchone()[0] == "1"
    assert (
        source.execute("SELECT revision FROM knowledge_revision").fetchone()[0]
        == old_revision
    )
    source.execute("BEGIN IMMEDIATE")
    assert not mark_knowledge_current(source, compute_knowledge_basis(source))
    source.rollback()

    def broken(*_):
        raise RuntimeError("mirror busy")

    monkeypatch.setattr("esdc.corpus.mirror.refresh_all", broken)
    report = _run(source, duck_conn, flaky)
    assert report.projection_error == "mirror busy" and report.docs_processed == 1
    assert len(calls) == 3 and "# Two" in calls[-1]
    assert source.execute(query).fetchone()[0] == "2"
    assert reader.execute(query).fetchone()[0] == "1"
    reader.commit()
    assert reader.execute(query).fetchone()[0] == "2"
    reader.close()
    assert (
        source.execute("SELECT value_json FROM previous_kg_claim").fetchone()[0] == "1"
    )
    assert (
        source.execute("SELECT revision FROM knowledge_revision").fetchone()[0]
        != old_revision
    )
    source.execute("BEGIN IMMEDIATE")
    assert restore_previous_generation(source)
    assert source.execute(query).fetchone()[0] == "1"
    assert len(KnowledgeStore(source).claims_for_doc("DOC-1")[0].locations) == 2
    source.rollback()
    assert source.execute(query).fetchone()[0] == "2"
    source.execute("UPDATE documents SET markdown='replacement'")
    assert not restore_previous_generation(source)
    source.rollback()


def test_limit_and_cancel_leave_published_snapshot(source, duck_conn):
    _run(source, duck_conn, lambda _: _response(1))
    _run(source, duck_conn, lambda _: _response(2), force=True, limit=1)
    assert KnowledgeStore(source).claims_for_doc("DOC-1")[0].value == 1
    assert (
        _run(source, duck_conn, lambda _: pytest.fail("already staged")).docs_skipped
        == 1
    )
    assert KnowledgeStore(source).claims_for_doc("DOC-1")[0].value == 2

    def cancel(_):
        raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _run(source, duck_conn, cancel, force=True)
    assert not source.in_transaction
    assert KnowledgeStore(source).claims_for_doc("DOC-1")[0].value == 2


def test_guard_rehashes_on_same_connection_mutation(source, duck_conn):
    source.execute("UPDATE documents SET markdown='# One\nText\n# Two\nText'")
    source.commit()
    calls = []

    def mutation(prompt):
        calls.append(prompt)
        source.execute("UPDATE documents SET markdown='changed'")
        source.commit()
        return _response(1, "Text")

    assert _run(source, duck_conn, mutation).docs_failed == 1
    assert len(calls) == 1
    assert not source.execute("SELECT * FROM learn_section_state").fetchone()
    assert not knowledge_freshness(source).fresh


def test_guard_hash_cost_independent_of_inventory(source, duck_conn):
    source.executemany(
        "INSERT INTO documents(doc_id,file_hash,markdown) VALUES(?,?,?)",
        [(f"d{i}", f"h{i}", "# Heading\nFirst\n## Next\nSecond") for i in range(8)],
    )
    source.commit()
    scans = []

    def trace(sql):
        if 'FROM "documents" ORDER BY' in sql and "markdown" in sql:
            scans.append(sql)

    source.set_trace_callback(trace)

    def empty(_):
        assert not source.in_transaction
        return '{"entities":[],"claims":[],"unknown_types":[]}'

    assert _run(source, duck_conn, empty).docs_processed == 9
    source.set_trace_callback(None)
    assert 2 <= len(scans) <= 8


def test_guard_detects_other_wal_writer_before_second_section(source, duck_conn):
    source.execute("UPDATE documents SET markdown='# One\nText\n# Two\nText'")
    source.commit()
    writer = sqlite3.connect(source.execute("PRAGMA database_list").fetchone()[2])
    calls = []

    def mutation(prompt):
        calls.append(prompt)
        writer.execute("UPDATE documents SET markdown='changed'")
        writer.commit()
        return _response(1, "Text")

    try:
        assert _run(source, duck_conn, mutation).docs_failed == 1
        assert len(calls) == 1
        assert not source.execute("SELECT * FROM learn_section_state").fetchone()
        assert not knowledge_freshness(source).fresh
    finally:
        writer.close()


def test_failure_after_pointer_switch_rolls_back_every_table(source, duck_conn):
    _run(source, duck_conn, lambda _: _response(1))
    before = source.execute(
        "SELECT active,revision FROM learn_generation,knowledge_revision"
    ).fetchone()
    source.execute(
        "CREATE TRIGGER abort_publish BEFORE DELETE ON learn_candidate_doc "
        "BEGIN SELECT RAISE(ABORT,'publication failed'); END"
    )
    with pytest.raises(sqlite3.IntegrityError, match="publication failed"):
        _run(source, duck_conn, lambda _: _response(2), force=True)
    assert not source.in_transaction
    assert (
        source.execute(
            "SELECT active,revision FROM learn_generation,knowledge_revision"
        ).fetchone()
        == before
    )
    assert KnowledgeStore(source).claims_for_doc("DOC-1")[0].value == 1
    source.execute("DROP TRIGGER abort_publish")
    _run(source, duck_conn, lambda _: pytest.fail("already staged"))
    assert KnowledgeStore(source).claims_for_doc("DOC-1")[0].value == 2


def test_guideline_changed_during_provider_call(source, duck_conn):
    from esdc.configs import Config
    from esdc.knowledge.guideline import default_guideline_path

    def change(_):
        (Config.get_db_dir() / "guideline.yaml").write_bytes(
            default_guideline_path().read_bytes() + b"\n# updated\n"
        )
        return _response(1)

    assert _run(source, duck_conn, change).docs_failed == 1
    assert not source.execute("SELECT 1 FROM learn_section_state").fetchone()
    assert not knowledge_freshness(source).fresh


def test_toggle_and_identical_force_advance_revision(source, duck_conn, monkeypatch):
    from esdc.configs import Config
    from esdc.knowledge.publication import knowledge_revision

    source.execute("UPDATE documents SET markdown='# One\nfact\n# Two\nfact'")
    source.commit()
    calls = []

    def fake(prompt):
        calls.append(prompt)
        return _response(7, "fact")

    _run(source, duck_conn, fake)
    assert len(calls) == 2
    before = knowledge_revision(source)
    _run(source, duck_conn, fake, force=True)
    assert len(calls) == 4
    assert before and knowledge_revision(source) != before
    monkeypatch.setattr(Config, "get_iris_config", lambda: {"section_learning": False})
    assert not knowledge_freshness(source).fresh
    assert _run(source, duck_conn, fake).docs_processed == 1
    assert len(calls) == 5 and "# One" in calls[-1] and "# Two" in calls[-1]
    source.execute("DELETE FROM documents")
    invalidate_knowledge_after_dependency_change(source, actor="delete")
    source.commit()
    assert not source.execute("SELECT 1 FROM learn_section_state").fetchone()
    assert not source.execute("SELECT 1 FROM kg_claim_evidence").fetchone()
    assert not source.execute("SELECT 1 FROM kg_claim").fetchone()
