"""Synthetic tool invocation through both Responses presentation modes."""

import json
import sqlite3
from contextlib import closing
from unittest.mock import Mock

import pytest
from langchain_core.messages import AIMessage

from esdc.chat import tools
from esdc.chat.context_manager import AgentState
from esdc.chat.event_streamer import _StreamState
from esdc.chat.evidence import access_scope
from esdc.chat.query_classifier import route_query
from esdc.chat.tool_dispatch import dispatch
from esdc.chat.tool_output import tool_result
from esdc.configs import Config
from esdc.corpus.navigation import verify_citation
from esdc.server.responses_events import format_sse_event
from esdc.server.responses_wrapper import _ResponseOutput
from esdc.server.stream_utils import SSE_LINE_BYTE_LIMIT


@pytest.fixture
def document(tmp_path, monkeypatch):
    monkeypatch.setattr(Config, "get_db_dir", lambda: tmp_path)
    monkeypatch.setattr(Config, "get_iris_config", lambda: Config.IRIS_DEFAULTS)
    text = (
        "<!-- page 1: native -->\n# Approval\n"
        + '中"\\' * 14000
        + "\n<!-- page 2: llm_ocr -->\n## Exceptions\nOnly 2 wells."
    )
    with closing(sqlite3.connect(tmp_path / "esdc.sqlite")) as conn:
        conn.execute("CREATE TABLE documents(doc_id, file_name, markdown)")
        conn.execute("INSERT INTO documents VALUES('d', 'a.pdf', ?)", (text,))
        conn.commit()
        yield conn, text


@pytest.mark.asyncio
async def test_navigation_and_split_cursors(document):
    conn, text = document
    outline = json.loads(
        tools.get_document_structure.invoke({"doc_id": "d", "depth": 2})
    )
    root, child = outline["sections"]
    assert child["parent_id"] == root["section_id"]
    hits = json.loads(
        tools.search_within_document.invoke(
            {"doc_id": "d", "section_id": child["section_id"], "query": "wells"}
        )
    )
    assert hits["sources"][0]["start_page"] == 2
    pages = json.loads(
        tools.read_document_pages.invoke({"doc_id": "d", "start_page": 2})
    )
    assert "hlm. 2" in pages["citations"][0]
    assert "Only 2 wells" in pages["text"]
    args = {"doc_id": "d", "section_id": root["section_id"], "max_chars": 40000}
    read = tools.read_document_section
    message = tool_result(read.name, "one", await read.ainvoke(args))
    assert isinstance(message.content, str)
    model = json.loads(message.content)
    client = json.loads(message.artifact["client_result"])
    assert (
        len(message.content) <= 10000 < len(message.artifact["client_result"]) <= 40000
    )
    assert model["cursor"] != client["cursor"]
    for view in (model, client):
        assert view["text"] == text[: len(view["text"])]
        ref = view["sources"][0]
        assert verify_citation(conn, ref, view["text"])
        nxt = json.loads(read.invoke({**args, "cursor": view["cursor"]}))
        assert nxt["sources"][0]["start_char"] == ref["end_char"]
        assert text.startswith(view["text"] + nxt["text"])
    continued = {**args, "cursor": model["cursor"]}
    token = access_scope.set("other")
    try:
        assert json.loads(read.invoke(continued))["status"] == "stale"
    finally:
        access_scope.reset(token)
    assert (
        json.loads(read.invoke({**continued, "max_chars": 39999}))["status"] == "stale"
    )
    conn.execute("UPDATE documents SET markdown='changed'")
    conn.commit()
    assert json.loads(read.invoke(continued))["status"] == "stale"


@pytest.mark.parametrize("stream", [True, False])
def test_sources_are_scoped_to_the_view_and_deduplicated(document, stream):
    read = tools.read_document_pages
    msg = tool_result(
        read.name,
        "id",
        read.invoke(
            {"doc_id": "d", "start_page": 1, "end_page": 2, "max_chars": 40000}
        ),
    )
    state = _StreamState()
    state.pending["id"] = read.name
    (event,) = state.tool_events({"messages": [msg]})
    assert event["source"] == event["sources"][0] == msg.artifact["sources"][0]
    assert event["model_sources"] == msg.response_metadata["sources"]
    assert event["source"]["end_char"] > event["model_sources"][0]["end_char"]
    output = _ResponseOutput(stream)
    for call in ["id", "again"]:
        list(output.consume({**event, "tool_call_id": call}, False))
    list(output.consume({"type": "token", "content": "answer"}, False))
    list(output.close_text())
    assert output.items[0]["sources"] == event["sources"]
    annotations = output.items[-1]["content"][0]["annotations"]
    assert annotations == [{"type": "source_citation", **event["model_sources"][0]}]
    assert not _ResponseOutput(stream).sources


def test_disabled_navigation_and_failed_reads_never_cite(monkeypatch):
    monkeypatch.setattr(
        Config, "get_iris_config", lambda: {"document_navigation": False}
    )
    result = tools.read_document_pages.invoke({"doc_id": "d", "start_page": 1})
    assert json.loads(result)["status"] == "not_available"
    for status in (
        "stale",
        "not_available",
        "error",
        "ambiguous",
        "time_unknown",
        "no_results",
    ):
        msg = tool_result(
            "read_document_pages",
            "id",
            {"status": status, "sources": [{"doc_id": "wrong"}]},
        )
        event = _StreamState().callback_result("read_document_pages", msg)
        assert "sources" not in event
        assert event["evidence_status"] == status


def test_temporal_exploration_filters_and_ambiguity(monkeypatch, tmp_path):
    monkeypatch.setattr(Config, "get_db_dir", lambda: tmp_path)
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: tmp_path / "empty.duckdb")
    graph = Mock()
    hits = [
        {"entity_id": k, "entity_type": "pod", "name": "Sample"} for k in ("P1", "P2")
    ]
    graph.find.return_value = hits
    ref = {"src_id": "P2", "dst_id": "P1", "rel": "REVISES", "edge_id": 1}
    graph.traverse.return_value = {
        "paths": [{"edges": [ref]}],
        "sources": [ref, ref],
        "truncated": True,
        "status": "ok",
    }
    monkeypatch.setattr(tools, "_get_instance_graph", lambda: graph)
    monkeypatch.setattr(tools, "_get_tool_cache", Mock)
    monkeypatch.setattr(
        tools, "_get_knowledge_context", Mock(side_effect=AssertionError)
    )
    options = {
        "direction": "outbound",
        "as_of": "2025-01-01",
        "relation_types": ["REVISES"],
        "depth": 2,
        "limit": 3,
    }
    args = {"entity_type": "pod", **options}
    result = tools.explore_entity.invoke({"entity": "Sample", **args})
    assert json.loads(result)["status"] == "ambiguous"
    graph.traverse.assert_not_called()
    result = tools.explore_entity.invoke({"entity": "P2", **args})
    graph.traverse.assert_called_once_with("pod", "P2", **options)
    assert json.loads(result)["related"]["REVISES"] == [ref]
    msg = tool_result("explore_entity", "id", result)
    assert len(msg.response_metadata["sources"]) == 1
    assert msg.response_metadata["sources"][0]["resource_type"] == "relation"
    graph.neighbors.assert_not_called()
    graph.traverse.return_value = {"status": "no_results", "paths": [], "sources": []}
    result = tools.explore_entity.invoke({"entity": "P2", **args})
    assert json.loads(result)["status"] == "no_results"
    graph.neighbors.return_value = {}
    claims = [{"value": "verified"}]
    monkeypatch.setattr(tools, "_get_knowledge_context", lambda *_: (None, claims))
    result = json.loads(tools.explore_entity.invoke({"entity": "P2"}))
    assert result["status"] == "success" and result["claims"] == claims


def test_matrix_is_versioned_and_can_be_disabled(monkeypatch):
    monkeypatch.setattr(Config, "get_iris_config", lambda: {"compiled_domain": True})
    result = tools.knowledge_traversal.invoke({"topic": "transition", "entity": "E3"})
    msg = tool_result("knowledge_traversal", "id", result)
    assert ">>> E3 → E0, E2, E5" in result
    assert msg.response_metadata["sources"][0]["version"]
    assert any(
        ref.get("rule_id") == "RE5010" for ref in msg.response_metadata["sources"]
    )
    monkeypatch.setattr(Config, "get_iris_config", lambda: {"compiled_domain": False})
    monkeypatch.setattr(tools, "_query_graph", lambda *args: ("legacy", None))
    assert tools.knowledge_traversal.invoke({"topic": "transition"}) == "legacy"


def test_large_utf8_page_is_still_resumable_on_the_wire(document):
    conn, _ = document
    text = "<!-- page 1: native -->\n" + "𐍈" * 40000
    conn.execute("UPDATE documents SET markdown=?", (text,))
    conn.commit()
    args = {"doc_id": "d", "start_page": 1, "max_chars": 40000}
    reader = tools.read_document_pages
    event = _StreamState().callback_result(
        reader.name, tool_result(reader.name, "call", reader.invoke(args))
    )
    output = _ResponseOutput(True)
    done = list(output.consume(event, False))[-1]
    frame = format_sse_event(done)
    assert len(frame.encode()) <= SSE_LINE_BYTE_LIMIT
    item = json.loads(frame.split("data: ", 1)[1])["item"]
    view = json.loads(item["output"][0]["text"])
    assert verify_citation(conn, item["source"], view["text"])
    more = json.loads(reader.invoke({**args, "cursor": item["cursor"]}))
    assert more["sources"][0]["start_char"] == len(view["text"])


def test_long_annotation_history_keeps_complete_references():
    refs = [
        {"type": "source_citation", "doc_id": str(i), "section_id": "s" * 256}
        for i in range(1000)
    ]
    event = {
        "type": "response.content_part.done",
        "part": {"type": "output_text", "text": "answer", "annotations": refs},
    }
    frame = format_sse_event(event)
    assert len(frame.encode()) <= SSE_LINE_BYTE_LIMIT
    part = json.loads(frame.split("data: ", 1)[1])["part"]
    assert part["annotations_truncated"]
    assert part["annotations"] == refs[: len(part["annotations"])]
    assert 0 < len(part["annotations"]) < len(refs)
    assert len(event["part"]["annotations"]) == 1000


@pytest.mark.asyncio
async def test_dispatch_checks_candidate_and_binds_scope(document):
    read = tools.read_document_pages
    state: AgentState = {
        "system_prompt": "",
        "context_metadata": {},
        "messages": [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "read_document_pages",
                        "id": doc_id,
                        "args": {"doc_id": doc_id, "start_page": 2},
                    }
                    for doc_id in ("other", "d")
                ],
            )
        ],
        "access_scope": "session",
        "candidate_ids": ["d"],
        "allowed_tools": [read.name],
        "tool_call_count": 0,
    }
    result = await dispatch(state, {read.name: read}, set(), {read.name})
    rejected, accepted = result["messages"]
    assert rejected.status == "error"
    assert result["tool_execution_count"] == 1
    ref = accepted.response_metadata["sources"][0]
    assert verify_citation(document[0], ref, access_scope="session")
    assert not verify_citation(document[0], ref)
    assert access_scope.get() == ""


def test_search_preview_excludes_segments_outside_the_visible_text(document):
    read = tools.read_document_pages
    page = json.loads(read.invoke({"doc_id": "d", "start_page": 2}))
    hit = {"doc_id": "d", "chunk_text": page["text"], "sources": []}
    pos = 0
    for ref in page["sources"]:
        end = pos + ref["end_char"] - ref["start_char"]
        hit["sources"].append({**ref, "chunk_start": pos, "chunk_end": end})
        pos = end
    data = {"status": "success", "results": [hit]}
    msg = tool_result("document_search", "id", data)
    assert msg.response_metadata["sources"] == hit["sources"]
    hit["chunk_text"] = ""
    msg = tool_result("document_search", "id", data)
    assert not msg.response_metadata.get("sources")


def test_graph_preview_only_cites_complete_paths():
    refs = [{"rel": "REVISES", "edge_id": i, "evidence": "x" * 900} for i in range(20)]
    paths = [
        {"edges": [{"entity_id": str(i), "rel": "REVISES", "sources": [r]}]}
        for i, r in enumerate(refs)
    ]
    msg = tool_result(
        "explore_entity",
        "id",
        {
            "status": "success",
            "entity": {"entity_id": "P"},
            "paths": paths,
            "sources": refs,
        },
    )
    assert isinstance(msg.content, str)
    visible = json.loads(msg.content)
    assert visible["truncated"]
    assert 0 < len(visible["paths"]) < len(paths)
    assert [ref["edge_id"] for ref in msg.response_metadata["sources"]] == list(
        range(len(visible["paths"]))
    )


@pytest.mark.asyncio
async def test_strategy_dispatch_uses_route_year_and_shared_calculation(monkeypatch):
    import duckdb

    from esdc.chat.skills.strategic import strategic_analysis_data

    conn = duckdb.connect(":memory:")
    conn.execute("""
        CREATE TABLE project_resources AS
        SELECT 2025 report_year, 2026 onstream_year, 'P1' project_id,
            'First' project_name, 'A' wk_name, '' operator_name, '' field_name,
            'X2. Development Undetermined' project_level, '2. Middle Value' uncert_level,
            1 rec_oc, 1 rec_an, 100 rec_mboe, '' project_remarks
    """)
    conn.execute(
        "INSERT INTO project_resources SELECT * REPLACE(2026 AS report_year) FROM project_resources"
    )
    conn.execute("""CREATE TABLE project_timeseries(
        project_id TEXT, report_year INTEGER, year INTEGER,
        tpf_oc DOUBLE, tpf_an DOUBLE)""")
    monkeypatch.setattr(tools, "get_db_connection", lambda **kwargs: conn)
    name = strategic_analysis_data.name
    state: AgentState = {
        "system_prompt": "",
        "context_metadata": {},
        "messages": [
            AIMessage(
                content="",
                tool_calls=[{"name": name, "id": "strategy", "args": {"wk_name": "A"}}],
            )
        ],
        "allowed_tools": [name],
        "tool_call_count": 0,
        "routing_decision": route_query("Analisis strategis nasional WAP 2025"),
    }
    result = await dispatch(state, {name: strategic_analysis_data}, set(), set())
    (msg,) = result["messages"]
    data = json.loads(msg.content)["result"]
    assert data["report_year"] == 2025
    assert data["exploration_highlights"]["total_rec_mboe"] == 100
    assert [s["period"] for s in msg.response_metadata["sources"]] == ["2025", "2025"]
    original = state["messages"][0]
    assert isinstance(original, AIMessage)
    assert "report_year" not in original.tool_calls[0]["args"]
