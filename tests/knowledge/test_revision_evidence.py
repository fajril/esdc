"""A signed revision, a later exception and a distinct reporting date."""

from __future__ import annotations

import hashlib
import json
from contextlib import closing
from datetime import date
from uuid import uuid4

import duckdb
import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from esdc.chat import tools
from esdc.chat.agent import create_agent
from esdc.chat.domain_knowledge.instance_graph import InstanceGraphManager
from esdc.chat.memory import create_checkpointer
from esdc.chat.query_classifier import route_query
from esdc.configs import Config
from esdc.corpus.navigation import backfill_document_index, verify_citation
from esdc.corpus.store import _SQLITE_DOC_DDL
from esdc.knowledge.learn import run_learn
from esdc.pod_registry.store import get_sqlite_writer_connection
from tests.knowledge.conftest import _issue_pod
from tests.test_route_evidence import Recorder, call, request

QUESTION = (
    "Apakah POD Kenari direvisi? Tunjukkan surat dan halaman yang mengubah "
    "komitmen sumur, lalu bandingkan dengan realisasi proyek pada WAP 2025."
)


def seed_revision(tmp_path, monkeypatch):
    """Create two linked decisions and three WAP observations for both clients."""
    database = tmp_path / "esdc.duckdb"
    source = tmp_path / "esdc.sqlite"
    monkeypatch.setattr(Config, "get_db_dir", lambda: tmp_path)
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: database)
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: None)
    settings = Config.get_iris_config() | {"graph_backend": "sqlite"}
    monkeypatch.setattr(Config, "get_iris_config", lambda: settings)
    ids = []
    sequences = []
    documents = []
    quotes = ["Komitmen awal: 7 sumur.", "Komitmen revisi: 9 sumur."]

    def extract(prompt: str) -> str:
        if "Document markdown:" not in prompt:
            return "POD Kenari"
        claims = [
            {
                "type": "commitment",
                "predicate": "well_count",
                "value": count,
                "unit": "sumur",
                "evidence": quote,
            }
            for quote, count in zip(quotes, [7, 9], strict=True)
            if quote in prompt
        ]
        return json.dumps({"entities": [], "claims": claims, "unknown_types": []})

    with closing(get_sqlite_writer_connection(source)) as conn:
        conn.execute(_SQLITE_DOC_DDL)
        conn.execute(
            "INSERT INTO m_project(project_id,project_name,is_active) "
            "VALUES ('P-TEST008-01','Kenari',1)"
        )
        for rev, quote in enumerate(quotes):
            day = date(2022 + rev, 3, 1)
            letter = f"SRT-000{rev + 1}/SKKMA0000/{day.year}/S1"
            seq = _issue_pod(
                conn,
                approval_date=day,
                daily_slot=1,
                rev_num=rev,
                pod_name="POD Kenari" + (" Revisi 1" if rev else ""),
                pod_letter_num=letter,
            )
            pod = conn.execute(
                "SELECT pod_id FROM m_pod WHERE pod_id_seq=?", (seq,)
            ).fetchone()[0]
            ids.append(pod)
            sequences.append(seq)
            if rev:
                conn.execute(
                    "UPDATE m_pod SET superseded_by=?, is_latest=0 WHERE pod_id=?",
                    (seq, ids[0]),
                )
            conn.execute(
                "INSERT INTO pod_project(pod_project_uuid,pod_id_seq,project_id,"
                "is_main_project,is_auto_inferred) VALUES (?,?,'P-TEST008-01',1,0)",
                (str(uuid4()), seq),
            )
            text = (
                "<!-- page 1: native -->\n# Keputusan\n"
                + ("Ketentuan umum.\n" * 1600 if rev else "")
                + f"<!-- page 2: native -->\n# Komitmen\n{quote}\n"
                + "## Pengecualian\nTunda saat banjir."
            )
            sha = hashlib.sha256(text.encode()).hexdigest()
            documents.append(sha[:16])
            conn.execute(
                "INSERT INTO documents(doc_id,file_name,file_path,file_hash,doc_type,"
                "doc_number,doc_date,markdown,extraction_method,embedding_model,"
                "page_count) VALUES (?,?,?,?,'letter',?,?,?,'native','local',2)",
                (
                    sha[:16],
                    f"{rev}.pdf",
                    f"{rev}.pdf",
                    sha,
                    letter,
                    day.isoformat(),
                    text,
                ),
            )
            conn.execute("INSERT INTO pod_document VALUES (?,?)", (seq, sha[:16]))
        for year, actual in ((2023, None), (2024, 0), (2025, 6)):
            conn.execute(
                "INSERT INTO pod_monitoring(monpod_uuid,pod_id_seq,pod_id,"
                "reported_date,is_completed,pod_stage_id,well_total_real) "
                "VALUES (?,?,?,?,0,1,?)",
                (str(uuid4()), sequences[1], ids[1], f"{year}-12-31", actual),
            )
        conn.commit()
        assert backfill_document_index(conn, dry_run=False)["indexed"] == 2
        with duckdb.connect(str(database)) as target:
            report = run_learn(
                sqlite_conn=conn, duck_conn=target, llm_caller=extract, progress=False
            )
            assert not report.projection_error, report.projection_error
            assert report.claims_written == 2 and report.docs_failed == 0
    return ids, documents, quotes


def revision_dialogue(ids, documents):
    query = (
        "SELECT m.pod_id, year(m.reported_date) AS report_year, m.well_total_real "
        "FROM pod_monitoring m JOIN pod_project p USING(pod_id_seq) "
        f"WHERE m.pod_id='{ids[1]}' AND p.project_id='P-TEST008-01' "
        "AND year(m.reported_date)=2025"
    )
    return (
        call(
            "entity_knowledge_explorer",
            entity=ids[1],
            entity_type="pod",
            depth=2,
            relation_types=["REVISES", "ABOUT_POD"],
        ),
        call("read_document_pages", doc_id=documents[0], start_page=2),
        call("read_document_pages", doc_id=documents[1], start_page=2),
        call("sql_executor", query=query),
        AIMessage(content="Komitmen berubah dari 7 menjadi 9 sumur. Realisasi: 6."),
        call("read_document_pages", doc_id=documents[1], start_page=2),
        AIMessage(content="Tunda saat banjir."),
    )


async def test_compare_well_commitment_with_reported_actuals(tmp_path, monkeypatch):
    route = route_query(QUESTION)
    assert {"entity_history", "document_evidence", "resource_sql"} <= set(
        route.skill_names
    )
    ids, documents, quotes = seed_revision(tmp_path, monkeypatch)
    with closing(get_sqlite_writer_connection(tmp_path / "esdc.sqlite")) as conn:
        monkeypatch.setattr(
            tools, "_get_corpus_embedder", lambda: pytest.fail("Unexpected embedding")
        )
        exact = json.loads(
            await tools.search_documents.ainvoke(
                {"query": "Surat SRT-0002/SKKMA0000/2023/S1", "year": 2023}
            )
        )
        assert exact["status"] == "success", exact
        assert [r["doc_id"] for r in exact["results"]] == documents[1:]
        InstanceGraphManager.reset_for_tests()
        try:
            history = json.loads(
                await tools.explore_entity.ainvoke(
                    {
                        "entity": ids[1],
                        "entity_type": "pod",
                        "direction": "outbound",
                        "relation_types": ["REVISES"],
                    }
                )
            )
            assert history["status"] == "success", history
            assert ids[0] in json.dumps(history["related"]["REVISES"])
        finally:
            InstanceGraphManager.reset_for_tests()
        for key, quote in zip(documents, quotes, strict=True):
            page = json.loads(
                await tools.read_document_pages.ainvoke(
                    {"doc_id": key, "start_page": 2}
                )
            )
            assert quote in page["text"] and page["sources"]
            assert all(
                ref["start_page"] == 2 and verify_citation(conn, ref)
                for ref in page["sources"]
            )
        exception = json.loads(
            await tools.search_within_document.ainvoke(
                {"doc_id": documents[1], "query": "Pengecualian"}
            )
        )
        assert "Tunda saat banjir" in exception["text"]
    result = await tools.execute_sql.ainvoke(
        {
            "query": (
                "SELECT year(m.reported_date) AS wap,m.well_total_real "
                "FROM pod_monitoring m JOIN pod_project p USING(pod_id_seq) "
                f"WHERE p.project_id='P-TEST008-01' AND m.pod_id='{ids[1]}' "
                "ORDER BY 1"
            )
        }
    )
    assert "2023 | None" in result and "2024 | 0" in result and "2025 | 6" in result
    model = Recorder(*revision_dialogue(ids, documents))
    config: RunnableConfig = {"configurable": {"thread_id": "revision"}}
    chat = create_agent(
        model.chat_model, context_length=32768, checkpointer=create_checkpointer()
    )
    try:
        turn = await chat.ainvoke(request(QUESTION), config)
        assert not turn["missing_evidence"], turn["missing_evidence"]
        assert turn["read_pages"] == documents
        assert "Realisasi: 6" in turn["messages"][-1].text
        observations = [m for m in turn["messages"] if isinstance(m, ToolMessage)]
        assert all(m.response_metadata["sources"] for m in observations)
        assert "6" in observations[-1].text
        assert "revision_pages" in model.requests[2][1][0].text
        follow = await chat.ainvoke(request("Apa pengecualiannya?"), config)
        assert follow["routing_decision"].doc_id == documents[1]
        assert follow["messages"][-1].text == "Tunda saat banjir."
    finally:
        InstanceGraphManager.reset_for_tests()
