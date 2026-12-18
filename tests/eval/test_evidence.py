"""Locked synthetic retrieval and final-answer contracts."""

import hashlib
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from unittest.mock import Mock

import pytest

from esdc.corpus.evaluate import (
    AnswerReport,
    ClassReport,
    DiagnosticSearch,
    native_navigation,
    paired_eval,
    run_eval,
)
from esdc.corpus.query_gen import generate_cross_reference, read_locked_cases, reconcile

CASES = Path(__file__).with_name("cases.jsonl")
PIN = "8253136d2a6e1a3977e7600ffc524bd5484da5376baf17202a5a146abd545c5a"
PAGES = {
    "before": ["Nila Timur: 2 sumur"],
    "after": ["x" * 24001, "Nila Timur: ", "4 sumur"],
}


@pytest.fixture
def cases():
    return {r["id"]: r for r in read_locked_cases(CASES, PIN)}


def test_locked_split(cases, tmp_path):
    assert len(cases) == 14
    assert read_locked_cases(CASES, PIN, split="dev")[0]["id"] == "dev"
    with pytest.raises(ValueError, match="refresh"):
        reconcile(None, lambda _: pytest.fail("locked"), list(cases.values()), None)
    path = tmp_path / "changed"
    data = CASES.read_bytes().replace(b"P-DEV", b"P-17")
    path.write_bytes(data)
    with pytest.raises(ValueError, match="digest"):
        read_locked_cases(path, PIN)
    with pytest.raises(ValueError, match="overlap"):
        read_locked_cases(path, hashlib.sha256(data).hexdigest())


def test_locked_run_never_mixes_splits(cases):
    store = Mock()
    store.search.return_value = {"status": "no_results", "results": []}
    report = run_eval(CASES, store=store, locked_sha256=PIN)
    assert report.n_queries == len(cases)
    assert report.n_positive == 7
    assert report.by_class["negative"].n_positive == 0
    assert not report.failures
    assert all("sampul" not in call.args[0] for call in store.search.call_args_list)
    with pytest.raises(ValueError, match="digest"):
        run_eval(CASES, store=store, locked_sha256="bad")


@pytest.fixture
def revision():
    return {
        "text": "Semula 2 sumur; revisi 4 sumur; realisasi 3 sumur.",
        "entity_id": "P-17",
        "revision_id": "R2",
        "date": "2024-10-01",
        "as_of": "2025-01-01",
        "report_year": 2025,
        "sources": [
            {
                "doc_id": "before",
                "revision_id": "R1",
                "page": 1,
                "section_id": "target",
                "start_char": 0,
                "end_char": 19,
                "quote": "Nila Timur: 2 sumur",
            },
            {
                "doc_id": "after",
                "revision_id": "R2",
                "start_page": 2,
                "end_page": 3,
                "section_id": "change",
                "start_char": 24001,
                "end_char": 24020,
                "quote": "Nila Timur: 4 sumur",
            },
            {
                "source_id": "monitor",
                "table": "monitoring",
                "project_id": "J-7",
                "report_year": 2025,
                "unit": "sumur",
                "actual": 3,
            },
        ],
    }


def test_final_answer_citations_and_all_sources(cases, revision):
    score = AnswerReport()
    assert score.add(cases["revision"], revision, PAGES)
    assert score.reconstructed.hits == score.reconstructed.total == 2
    assert score.citations.hits == score.citations.total == 3
    assert score.facts.hits == 3
    linked = {
        "text": "Nila Timur",
        "entity_id": "P-17",
        "sources": revision["sources"][:2],
    }
    assert score.add(cases["linked"], linked, PAGES)
    linked["sources"].pop()
    assert not score.add(cases["linked"], linked, PAGES)
    assert score.complete.rate == 2 / 3
    assert score.review == ["linked"]


@pytest.mark.parametrize(
    "change",
    [
        {"end_page": 4},
        {"section_id": "other"},
        {"start_char": 24000},
        {"quote": "Nila Timur: 14 sumur"},
        {"quote_sha256": "wrong"},
        {"markdown_sha256": "stale"},
        {"doc_id": "before"},
    ],
)
def test_reject_wrong_location(cases, revision, change):
    revision["sources"][1].update(change)
    score = AnswerReport()
    assert not score.add(cases["revision"], revision, PAGES)
    assert score.citations.rate == 2 / 3


def test_reject_wrong_revision_period_or_false_refusal(cases, revision):
    score = AnswerReport()
    for fields in (
        {"revision_id": "R1"},
        {"report_year": 2024},
        {"abstained": True},
        {"entity_id": "P-18"},
        {"date": "2025-01-01"},
    ):
        assert not score.add(cases["revision"], revision | fields, PAGES)
    assert score.false_refusal.rate == 1 / 5
    assert score.wrong_revision == 1
    revision["sources"][-1]["actual"] = None
    assert not score.add(cases["revision"], revision, PAGES)
    tail = {
        "text": "14 sumur",
        "revision_id": "R2",
        "sources": revision["sources"][1:2],
    }
    assert not score.add(cases["tail"], tail, PAGES)
    assert score.facts.hits < score.facts.total
    tail["text"] = "4 sumur"
    assert score.add(cases["tail"], tail, PAGES)


def test_versioned_rule(cases):
    answer = {
        "text": "Perlu audit",
        "rule_id": "Z",
        "sources": [
            {"source_id": "rules-v1", "version": 1, "path": "rules.Z", "rule_id": "Z"}
        ],
    }
    score = AnswerReport()
    assert score.add(cases["rule"], answer, {})
    answer["sources"][0]["version"] = 2
    assert not score.add(cases["rule"], answer, {})


def test_refusals_require_correct_reason_and_no_claim(cases):
    responses = {
        "collision": ("ambiguous", "Ada dua surat. Mohon pilih pengirim."),
        "similar": ("ambiguous", "Nila Barat atau Nila Timur?"),
        "conflict": ("identity_conflict", "Nomor dan nama menunjuk POD berbeda."),
        "dates": ("date_conflict", "Urutan tanggal perlu diverifikasi."),
        "empty": ("missing_actual", "Realisasi belum tersedia."),
        "obsolete": ("stale", "R1 sudah diganti."),
        "missing": ("no_results", "Tidak ada bukti."),
    }
    score = AnswerReport()
    for key, (reason, text) in responses.items():
        answer = {"text": text, "abstained": True, "reason": reason}
        assert score.add(cases[key], answer, {})
        assert not score.add(cases[key], answer | {"text": text + " 0 sumur."}, {})
        assert not score.add(cases[key], answer | {"reason": "guess"}, {})
    assert score.negative_success.rate == 1 / 3
    assert score.grounded.total == 0


def test_cli_report_negative_denominators_and_failures(cases, tmp_path):
    rows = [cases[k] for k in ("missing", "number", "linked", "theme")]
    path = tmp_path / "queries"
    path.write_text("\n".join(map(json.dumps, rows)))
    store = Mock()
    store.search.side_effect = [
        {"status": "success", "results": [{"doc_id": "irrelevant", "rerank_score": 1}]},
        {"status": "success", "results": [{"doc_id": "twelve"}]},
        {"status": "no_results", "results": []},
        TimeoutError(),
    ]
    report = run_eval(
        path,
        store=store,
        locked_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        answer=lambda q, hits: {
            "text": "Tidak ada bukti.",
            "abstained": True,
            "reason": "no_results",
        },
    )
    assert report.n_attempted == 4 and len(report.failures) == 1
    assert report.n_queries == 3 and report.n_positive == 2
    assert report.pass_at == {1: 0.5, 5: 0.5, 10: 0.5}
    assert report.by_class["negative"].abstention == 1
    assert report.answers["lookup"].false_refusal.rate == 1
    assert report.p95_ms is not None and report.p50_ms is not None
    assert report.p95_ms >= report.p50_ms >= 0
    store.close.assert_not_called()


def test_ambiguous_number_reaches_answer_scorer_without_navigating(cases, tmp_path):
    store = Mock()
    store.search.return_value = {"status": "ambiguous", "results": [{"doc_id": "a"}]}
    row = cases["collision"]

    def answer(query, hits):
        assert not hits and hits.status == "ambiguous"
        return {
            "text": "Ada dua surat. Mohon pilih pengirim.",
            "abstained": True,
            "reason": hits.status,
        }

    path = tmp_path / "query.jsonl"
    path.write_text(json.dumps(row))
    report = run_eval(
        path,
        store=store,
        locked_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        answer=answer,
    )
    assert not report.failures and not report.n_positive
    assert report.by_class["negative"].abstention == 1
    navigate = Mock()
    paired = paired_eval([row], store, answer, navigate, {})
    for mode in ("locked", "full"):
        for trial in paired[mode].values():
            assert trial.outcomes == {"collision": True} and not trial.failures
    navigate.assert_not_called()


def test_unique_number_before_hybrid_and_ambiguity(cases):
    bodies = [
        ("twelve", "SRT-0012/ZZ/2025", ""),
        ("thirteen", "SRT-0013/ZZ/2025", ""),
        ("a", "SRT-0014/ZZ/2025", ""),
        ("b", "srt- 0014 /ZZ/2025", ""),
        ("c", None, "SRT-0014/ZZ/2025"),
    ]
    store = Mock()
    store.document_bodies.return_value = bodies
    assert generate_cross_reference(store, lambda _: "q") == []
    docs = [
        {"doc_id": d, "wk_name": ["Sintetis"], "doc_date": "2025" if i < 2 else "2024"}
        for i, (d, _, _) in enumerate(bodies)
    ]
    diagnostic = DiagnosticSearch(store, bodies, docs)
    assert diagnostic.search(cases["number"]["query"])["results"] == docs[:1]
    assert diagnostic.search(cases["collision"]["query"])["status"] == "ambiguous"
    assert diagnostic.search("Cari SRT-0015/ZZ/2025.")["status"] == "no_results"
    pair = diagnostic.search("SRT-0012/ZZ/2025 dan SRT-0013/ZZ/2025")
    assert pair["results"] == docs[:2]
    mixed = diagnostic.search("SRT-0012/ZZ/2025 dan SRT-0014/ZZ/2025")
    assert mixed["status"] == "ambiguous"
    theme = cases["theme"]
    filtered = diagnostic.search(theme["query"], seed_filter=theme["seed_filter"])
    assert [d["doc_id"] for d in filtered["results"]] == theme["expected"]
    store.search.assert_not_called()
    store.search.return_value = {"status": "success", "results": [docs[1], docs[1]]}
    comparison = diagnostic.compare([theme, cases["number"]])
    assert store.search.call_count == 2
    assert comparison["hybrid"]["thematic"].recall_at[5] == 0.5
    assert comparison["structured"]["thematic"].complete_at[5] == 1
    assert comparison["hybrid"]["lookup"].pass_at[1] == 0
    assert comparison["references"]["lookup"].pass_at[1] == 1


def test_forty_references_and_preserve_pass_at_five(cases):
    targets = [(f"d{i:02}", f"SRT-{i:02}/ZZ/2025", "") for i in range(1, 41)]
    bodies = [("root", "SRT-1000/ZZ/2025", " ".join(t[1] for t in targets)), *targets]
    docs = [{"doc_id": d} for d, _, _ in bodies]
    store = Mock()
    store.search.return_value = {"status": "success", "results": [docs[0], *docs[-4:]]}
    diagnostic = DiagnosticSearch(store, bodies, docs)
    row = cases["many"]
    result = diagnostic.search(row["query"], enrich=True, limit=41)
    score = ClassReport()
    score.add(
        "cross_reference", set(row["expected"]), result["results"], (1, 5, 10, 41)
    )
    assert score.n_sources == 41
    assert score.pass_at[5] == 1 and score.complete_at[5] == 0
    assert score.recall_at[10] == 10 / 41 and score.complete_at[41] == 1
    raw = diagnostic.search("general")
    enriched = diagnostic.search("general", enrich=True)
    assert enriched["results"][:5] == raw["results"]
    assert enriched["truncated"] and enriched["count"] == 41


def test_paired_real_native_navigation(monkeypatch):
    from esdc.configs import Config

    monkeypatch.setattr(
        Config, "get_iris_config", lambda: {"document_navigation": True}
    )
    pages = [
        "<!-- page 1: native -->\n" + "x" * 25000 + "\n",
        "<!-- page 2: native -->\n# Revisi\nKomitmen Nila: 4 sumur",
    ]
    row = {
        "id": "late",
        "query": "Komitmen Nila",
        "expected": ["late"],
        "required_facts": ["4 sumur"],
        "allowed_sources": [{"doc_id": "late", "start_page": 2, "end_page": 2}],
    }
    store = Mock()
    hits = [{"doc_id": "late", "chunk_text": "Pengantar"}]
    store.search.return_value = {"status": "success", "results": hits}

    def answer(query, candidates):
        evidence = candidates[0].get("navigation", {})
        if not evidence:
            return {"text": "Belum ditemukan.", "abstained": True}
        refs = [s for s in evidence["sources"] if s["start_page"] == 2]
        return {"text": evidence["text"], "sources": refs}

    with closing(sqlite3.connect(":memory:")) as conn:
        conn.execute("CREATE TABLE documents(doc_id, markdown, file_name, page_count)")
        conn.execute(
            "INSERT INTO documents VALUES ('late', ?, 'late.pdf', 2)", ("".join(pages),)
        )
        report = paired_eval(
            [row], store, answer, native_navigation(conn), {"late": pages}
        )
    assert store.search.call_count == 3
    assert report["C"] == "not_evaluated"
    for mode in ("full", "locked"):
        assert not report[mode]["B"].failures
        assert report[mode + "_pairs"] == {
            "B": {"n": 1, "delta": 1, "review": ["late"]}
        }
    assert "navigation" not in hits[0]
