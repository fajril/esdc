"""Exercise the compiled graph and the real resource gates without an API key."""

import asyncio
import json
import time
from typing import Any, cast

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import MemorySaver

from esdc.chat.agent import (
    MAX_TOOL_CALLS,
    create_agent,
    generate_conversation_tags,
    generate_conversation_title,
)
from esdc.chat.event_streamer import DEFAULT_RECURSION_LIMIT, astream_agent_events
from esdc.chat.prompts import get_system_prompt
from esdc.chat.query_classifier import route_query
from esdc.chat.tool_dispatch import MAX_PARALLEL_READS
from esdc.chat.tool_names import sanitize_tool_name
from esdc.chat.tool_output import MAX_TOOL_RESULT_CHARS, tool_result
from esdc.metrics import RequestMetrics, current_request


@pytest.fixture(autouse=True)
def no_sandbox(monkeypatch):
    monkeypatch.setattr("esdc.configs.Config.get_openterminal_config", lambda: None)


def _call(i: int, name: str = "Entity Resolver") -> dict[str, Any]:
    return {"id": f"call_{i}", "name": name, "args": {"i": i}}


class _Script:
    max_tokens: int

    def __init__(self, *replies):
        self.replies = iter(replies)
        self.bindings = []
        self.requests = []

    def bind_tools(self, tools):
        names = tuple(t.name for t in tools)
        self.bindings.append(names)
        owner = self

        class Bound:
            async def ainvoke(self, messages):
                owner.requests.append((names, messages))
                return next(owner.replies)

        return Bound()

    async def ainvoke(self, messages):
        self.requests.append(((), messages))
        return next(self.replies)


def _query(text="hello"):
    return {"messages": [HumanMessage(content=text)]}


@tool("Entity Resolver")
async def _resolver(i: int) -> str:
    """Resolve a synthetic entity."""
    return f"resolved-{i}"


async def test_reserve_quota_before_dispatch_and_force_unbound_synthesis():
    first = AIMessage(content="", tool_calls=[_call(i) for i in range(49)])
    last = AIMessage(content="", tool_calls=[_call(i) for i in range(49, 53)])
    model = _Script(first, last, AIMessage(content="done"))
    graph = create_agent(
        cast(BaseChatModel, model), tools=[_resolver], context_length=65536
    )
    state = await graph.ainvoke(_query())
    assert state["tool_execution_count"] == state["tool_call_count"] == MAX_TOOL_CALLS
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == [f"call_{i}" for i in range(53)]
    assert [m.content for m in results[:50]] == [f"resolved-{i}" for i in range(50)]
    assert all(
        m.status == "error" and "limit reached" in m.content for m in results[50:]
    )
    assert model.bindings == [("entity_resolver",)]
    assert model.requests[-1][0] == ()
    assert "limit reached" in model.requests[-1][1][0].content
    assert state["messages"][-1].content == "done"


async def test_fifty_serial_attempts_fit_recursion_limit_and_cannot_loop():
    # The unbound invocation deliberately defies the synthesis instruction.
    replies = [
        AIMessage(content="", tool_calls=[_call(i, "missing")]) for i in range(51)
    ]
    model = _Script(*replies)
    state = await create_agent(
        cast(BaseChatModel, model), tools=[_resolver], context_length=8000
    ).ainvoke(_query(), config={"recursion_limit": DEFAULT_RECURSION_LIMIT})
    assert state["tool_call_count"] == 50
    assert state["tool_execution_count"] == 0
    assert len(model.requests) == 51
    assert model.requests[-1][0] == ()
    assert state["messages"][-1].tool_call_id == "call_50"
    assert "limit reached" in state["messages"][-1].content


async def test_repair_ids_without_mutating_provider_and_keep_usage():
    calls = [_call(0), _call(1, "entity_resolver"), _call(2, "bad")]
    calls[1]["id"] = "call_0"
    calls[2]["id"] = None
    reply = AIMessage(
        content="",
        tool_calls=calls,
        usage_metadata={"input_tokens": 20, "output_tokens": 9, "total_tokens": 29},
        response_metadata={"model": "provider"},
    )
    model = _Script(
        reply, AIMessage(content="", tool_calls=[_call(0)]), AIMessage(content="ok")
    )
    graph = create_agent(
        cast(BaseChatModel, model), tools=[_resolver], context_length=8192
    )
    state = await graph.ainvoke(_query())
    answers = [m for m in state["messages"] if isinstance(m, AIMessage)]
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    ids = [tc["id"] for m in answers for tc in m.tool_calls]
    assert all(ids) and len(set(ids)) == 4 and ids[0] == "call_0"
    assert [m.tool_call_id for m in results] == ids
    assert results[1].content == "resolved-1"
    assert results[2].status == "error"
    assert answers[0].usage_metadata == reply.usage_metadata
    assert answers[0].response_metadata == reply.response_metadata
    assert [tc["id"] for tc in reply.tool_calls] == ["call_0", "call_0", None]


async def test_external_handoff_in_real_agent_includes_only_accepted_external_ids():
    @tool("client_fn")
    async def client(i: int) -> str:
        """Client tool that must never execute here."""
        pytest.fail("External callback invoked")

    @tool("Entity Resolver")
    async def broken(i: int) -> str:
        """Return an error for the last in-budget call."""
        if i == 49:
            raise ValueError("bad entity")
        return "ok"

    calls = [
        _call(0, "client_fn"),
        _call(1, "entity_resolver"),
        *[_call(i) for i in range(2, 50)],
        _call(50, "client_fn"),
    ]
    model = _Script(AIMessage(content="", tool_calls=calls))
    graph = create_agent(
        cast(BaseChatModel, model),
        tools=[broken],
        external_tools=[client, _resolver],
        external_tool_names={"Entity Resolver", "entity_resolver", "client_fn"},
        context_length=65536,
    )
    events = [
        event
        async for event in astream_agent_events(graph, [HumanMessage(content="hi")])
        if event["type"] != "context_metadata"
    ]
    assert len(model.requests) == 1
    assert events[0]["type"] == "message_complete"
    assert len(events[0]["ai_message"].tool_calls) == 51
    assert events[-1]["type"] == "external_tool_call"
    assert events[-1]["tool_call_id"] == "call_0"
    assert all(e["type"] == "tool_result" for e in events[1:-1])
    assert [e["tool_call_id"] for e in events[1:-1]] == [
        f"call_{i}" for i in range(1, 51)
    ]
    assert "bad entity" in events[-3]["result"]
    assert "limit reached" in events[-2]["result"]
    assert events[-3]["status"] == events[-2]["status"] == "error"


async def test_parallel_reads_are_bounded_and_side_effects_are_barriers():
    concurrent = peak = 0
    order: list[int] = []
    started = asyncio.Event()

    @tool("Entity Resolver")
    async def delayed(i: int) -> str:
        """Read arbitrary data with deliberately out-of-order completion."""
        nonlocal concurrent, peak
        concurrent += 1
        peak = max(peak, concurrent)
        try:
            if concurrent == MAX_PARALLEL_READS:
                started.set()
            if i == 0:
                await started.wait()
            await asyncio.sleep(0)
            order.append(i)
            return str(i)
        finally:
            concurrent -= 1

    @tool("commit")
    async def commit(i: int) -> str:
        """Custom tool with side effects."""
        order.append(i)
        await asyncio.sleep(0)
        order.append(-i)
        return "ok"

    calls = [_call(i) for i in range(9)]
    calls[6] = _call(6, "commit")
    calls[7] = _call(7, "commit")
    model = _Script(AIMessage(content="", tool_calls=calls), AIMessage(content="ok"))
    graph = create_agent(
        cast(BaseChatModel, model), tools=[delayed, commit], context_length=65536
    )
    state = await asyncio.wait_for(graph.ainvoke(_query()), timeout=5)
    assert peak == MAX_PARALLEL_READS
    assert set(order[:6]) == set(range(6)) and order[6:] == [6, -6, 7, -7, 8]
    results = [m for m in state["messages"] if isinstance(m, ToolMessage)]
    assert [m.tool_call_id for m in results] == [call["id"] for call in calls]


async def test_shared_binding_and_request_local_counters_under_concurrency():
    class Shared:
        binds = 0

        def bind_tools(self, tools):
            self.binds += 1
            return self

        async def ainvoke(self, messages):
            answer = next((m for m in messages if isinstance(m, ToolMessage)), None)
            if answer:
                return AIMessage(content=answer.content)
            return AIMessage(content="", tool_calls=[_call(0)])

    shared = Shared()
    graph = create_agent(
        cast(BaseChatModel, shared), tools=[_resolver], context_length=8000
    )
    metrics = RequestMetrics(
        time.monotonic(), {"llm": asyncio.Semaphore(2), "tool": asyncio.Semaphore(2)}
    )
    token = current_request.set(metrics)
    try:
        states = await asyncio.gather(
            *(graph.ainvoke(_query(str(i))) for i in range(8))
        )
    finally:
        current_request.reset(token)
    assert shared.binds == 1
    for i, state in enumerate(states):
        assert state["tool_execution_count"] == state["tool_call_count"] == 1
        assert state["seen_call_ids"] == ["call_0"]
        assert state["messages"][0].content == str(i)
        assert state["messages"][-1].content == "resolved-0"
    assert metrics.values["model_invocation_count"] == 16
    assert metrics.values["tool_execution_count"] == 8
    assert metrics.values["tool_bind_count"] == 1
    assert metrics.values["tool_execution_ms"] > 0
    assert metrics.values["tool_bind_ms"] > 0


async def test_parallel_intents_keep_distinct_bindings_and_live_request_context():
    @tool("Semantic Search")
    async def semantic(i: int) -> str:
        """Additional tool for non-factual queries."""
        return str(i)

    @tool("SQL Executor")
    async def sql(i: int) -> str:
        """Available for both intents."""
        return str(i)

    class Model:
        binds = 0

        def bind_tools(self, tools):
            assert current_request.get() is None
            self.binds += 1
            names = [tool.name for tool in tools]

            class Bound:
                async def ainvoke(self, messages):
                    await asyncio.sleep(0)
                    request = current_request.get()
                    assert request is not None
                    return AIMessage(content=json.dumps([names, request.started]))

            return Bound()

    model = Model()
    graph = create_agent(
        cast(BaseChatModel, model), tools=[semantic, sql], context_length=65536
    )

    async def invoke(i):
        metrics = RequestMetrics(i, {"llm": asyncio.Semaphore(1)})
        token = current_request.set(metrics)
        try:
            query = "Berapa cadangan lapangan Duri?" if i % 2 else "hello"
            state = await graph.ainvoke(_query(query))
            names, request_id = json.loads(state["messages"][-1].content)
            assert request_id == i
            assert ("semantic_search" in names) == (i % 2 == 0)
            assert metrics.values["model_invocation_count"] == 1
        finally:
            current_request.reset(token)

    await asyncio.gather(*(invoke(i) for i in range(8)))
    assert model.binds == 2


async def test_checkpoint_reuse_resets_counters_and_does_not_persist_strategy():
    model = _Script(
        *(
            message
            for _ in range(3)
            for message in (
                AIMessage(id="reused-id", content="", tool_calls=[_call(0)]),
                AIMessage(id="reused-id", content="ok"),
            )
        )
    )
    graph = create_agent(
        cast(BaseChatModel, model),
        tools=[_resolver],
        context_length=65536,
        checkpointer=MemorySaver(),
    )
    for turn in range(3):
        state = await graph.ainvoke(
            _query(f"question {turn}"), config={"configurable": {"thread_id": "tui"}}
        )
        assert state["tool_call_count"] == state["tool_execution_count"] == 1
        assert len(state["messages"]) == 4 * (turn + 1)
        assert state["messages"][-1].content == "ok"
        assert not any(
            "## Query Analysis" in str(msg.content) for msg in state["messages"]
        )
        assert model.requests[-1][1][0].content.count("## Query Analysis") == 1


async def test_simple_query_escalates_on_inconclusive_answer():
    @tool("SQL Executor")
    async def unresolved(i: int) -> str:
        """Trigger broader search."""
        return '{"error":"Failed to execute query"}'

    @tool("Semantic Search")
    async def semantic(i: int) -> str:
        """A specialist tool."""
        return "hit"

    model = _Script(
        AIMessage(content="", tool_calls=[_call(1, "SQL Executor")]),
        AIMessage(content="", tool_calls=[_call(2, "Semantic Search")]),
        AIMessage(content="done"),
    )
    graph = create_agent(
        cast(BaseChatModel, model), tools=[unresolved, semantic], context_length=65536
    )
    state = await graph.ainvoke(_query("Berapa cadangan lapangan Duri?"))
    assert model.bindings == [("sql_executor",), ("sql_executor", "semantic_search")]
    assert len(model.requests[0][1][0].content) < len(model.requests[1][1][0].content)
    assert state["tool_call_count"] == state["tool_execution_count"] == 2
    assert state["tool_success_count"] == 1


async def test_specialist_bindings_and_guidance_on_one_reused_graph():
    lookups = [
        (
            "Berapa dokumen POD yang terbit tahun 2024?",
            {"Document Aggregator", "Document Reader"},
            "semantic_candidates",
        ),
        (
            "Cari surat persetujuan POD Duri tahun 2023.",
            {"Document Search", "Document Reader"},
            "offset=next_offset",
        ),
        (
            "Lapangan apa saja dalam radius 20 km dari lapangan Duri?",
            {"Spatial Resolver", "SQL Executor"},
            "wk_name",
        ),
        (
            "Apa isu teknis dalam project remarks terkait water cut?",
            {"Semantic Search", "SQL Executor"},
            "fallback_to_fts",
        ),
        (
            "Apakah level E3 bisa langsung berubah menjadi E4?",
            {"Knowledge Traversal"},
            'topic="transition"',
        ),
        (
            "Status proyek Abadi",
            {"Entity Resolver", "SQL Executor"},
            "Entity resolution",
        ),
        (
            "Project di 2024 yang menjadi reserves di 2025",
            {"SQL Executor", "Resources Column Guide", "Uncertainty Resolver"},
            "same project_id",
        ),
    ]
    broad = ["halo", "bagaimana tahun 2025?", "analisis strategis cadangan nasional"]
    model = _Script(*(AIMessage(content="ok") for _ in [*lookups, *broad]))
    graph = create_agent(cast(BaseChatModel, model), context_length=65536)
    full = get_system_prompt()
    for question, expected, guidance in lookups:
        await graph.ainvoke(_query(question))
        names, messages = model.requests[-1]
        assert {sanitize_tool_name(n) for n in expected} <= set(names)
        assert len(names) <= 5
        prompt = messages[0].content
        assert guidance in prompt and len(prompt) < 12000
        assert "report_year" in prompt and "uncert_level" in prompt
        if "Knowledge Traversal" in expected:
            assert "# KSMI reasoning playbook" in prompt
            assert "## Domain Definitions" not in prompt

    for question in broad:
        await graph.ainvoke(_query(question))
        names, messages = model.requests[-1]
        assert names == tuple(
            map(sanitize_tool_name, route_query(question).allowed_tools)
        )
        assert full in messages[0].content
        assert ("# Strategic analysis playbook" in messages[0].content) == (
            "strategis" in question
        )


@pytest.mark.parametrize(
    ("question", "name", "result"),
    [
        ("Cari surat Duri", "Document Search", {"status": "not_available"}),
        ("Jarak Duri ke Rokan", "Spatial Resolver", {"results": []}),
        (
            "Isu teknis dalam project remarks",
            "Semantic Search",
            {"remarks": {"status": "no_results"}, "documents": {"status": "success"}},
        ),
        ("Perbedaan E1 dan E2", "Knowledge Traversal", {"status": "not_found"}),
        ("Status proyek Abadi", "Entity Resolver", {"status": "ambiguous"}),
        ("Project di 2024 menjadi reserves di 2025", "SQL Executor", {"error": "bad"}),
    ],
)
async def test_specialist_miss_keeps_route_and_visualization_boundaries(
    monkeypatch, question, name, result
):
    @tool(name)
    async def lookup(i: int) -> str:
        """First lookup."""
        return json.dumps(result)

    @tool("Table Lister")
    async def tables(i: int) -> str:
        """Available after escalation."""
        return "project_resources"

    @tool("Code Interpreter")
    async def terminal(i: int) -> str:
        """Optional sandbox."""
        return "ok"

    @tool("client_fn")
    async def client(i: int) -> str:
        """Client-side tool."""
        pytest.fail("External callback invoked")

    monkeypatch.setattr("esdc.chat.agent.get_openterminal_tools", lambda: [terminal])
    model = _Script(
        AIMessage(content="", tool_calls=[_call(1, name)]),
        AIMessage(content="", tool_calls=[_call(2, "Table Lister")]),
        AIMessage(content="done"),
    )
    graph = create_agent(
        cast(BaseChatModel, model),
        tools=[lookup, tables],
        external_tools=[client],
        context_length=65536,
    )
    state = await graph.ainvoke(_query(question))
    initial = {sanitize_tool_name(name)}
    expected = [initial]
    if name != "Knowledge Traversal":
        expected.append(initial | {"table_lister"})
    assert [set(names) for names in model.bindings] == expected
    assert get_system_prompt() in model.requests[1][1][0].content
    assert state["tool_execution_count"] == len(expected)


def test_optional_corpus_miss_does_not_trigger_expansion_for_valid_remarks():
    result = tool_result(
        "Semantic Search",
        "id",
        {
            "remarks": {"status": "success", "results": [{"project_id": 1}]},
            "documents": {"status": "not_available"},
        },
    )
    assert not result.response_metadata.get("inconclusive")


async def test_small_window_preserves_an_alternative_after_a_failed_lookup():
    @tool("SQL Executor")
    async def sql(i: int) -> str:
        """A failed volume lookup needs an alternative source."""
        return '{"status":"no_results"}'

    @tool("Document Search")
    async def docs(i: int) -> str:
        """Unrelated large schema that prevents binding every tool."""
        pytest.fail("Unexpected document lookup")

    docs.description = "long description " * 1500
    model = _Script(
        AIMessage(content="", tool_calls=[_call(1, "SQL Executor")]),
        AIMessage(content="", tool_calls=[_call(2, "Entity Resolver")]),
        AIMessage(content="done"),
    )
    graph = create_agent(
        cast(BaseChatModel, model), tools=[sql, _resolver, docs], context_length=4096
    )
    state = await graph.ainvoke(_query("Berapa cadangan lapangan Duri?"))
    assert model.requests[0][0] == ("sql_executor",)
    assert model.requests[1][0] == ("entity_resolver", "sql_executor")
    assert state["tool_execution_count"] == 2
    assert state["messages"][-1].content == "done"


async def test_context_budget_includes_schema_and_preserves_repeat_guard():
    @tool("Entity Resolver")
    async def huge(i: int) -> str:
        """A very large observation."""
        return "content " * 4000

    model = _Script(
        *(AIMessage(content="", tool_calls=[_call(0)]) for _ in range(3)),
        AIMessage(content="done"),
    )
    model.max_tokens = 768
    graph = create_agent(cast(BaseChatModel, model), tools=[huge], context_length=4096)
    state = await graph.ainvoke(_query("berapa cadangan lapangan Duri?"))
    assert state["tool_call_count"] == 3
    assert state["tool_execution_count"] == 2
    assert state["context_metadata"]["schema_tokens"] > 0
    assert state["context_metadata"]["output_reserve"] == 768
    assert state["context_metadata"]["was_compacted"]
    assert "REPEATED CALL BLOCKED" in state["messages"][-2].content
    for _, request in model.requests:
        ids = [
            call["id"]
            for m in request
            if isinstance(m, AIMessage)
            for call in m.tool_calls
        ]
        assert ids == [m.tool_call_id for m in request if isinstance(m, ToolMessage)]


async def test_cancel_releases_global_limits_and_stops_pending_tools():
    active = 0
    entered = asyncio.Event()

    @tool("Entity Resolver")
    async def blocked(i: int) -> str:
        """Hold a single worker slot."""
        nonlocal active
        active += 1
        entered.set()
        try:
            await asyncio.Event().wait()
            return "unexpected"
        finally:
            active -= 1

    model = _Script(AIMessage(content="", tool_calls=[_call(i) for i in range(9)]))
    metrics = RequestMetrics(
        time.monotonic(), {"llm": asyncio.Semaphore(1), "tool": asyncio.Semaphore(1)}
    )
    token = current_request.set(metrics)
    try:
        graph = create_agent(
            cast(BaseChatModel, model), tools=[blocked], context_length=65536
        )
        task = asyncio.create_task(graph.ainvoke(_query()))
        await asyncio.wait_for(entered.wait(), timeout=5)
        assert active == 1
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    finally:
        current_request.reset(token)
    assert active == 0
    assert not any(sem.locked() for sem in metrics.slots.values())
    assert metrics.values["tool_execution_count"] == 1


async def test_title_and_tag_generation_bounds_and_metrics():
    model = _Script(AIMessage(content="z" * 500), AIMessage(content="x" * 500))
    metrics = RequestMetrics(time.monotonic(), {"llm": asyncio.Semaphore(1)})
    token = current_request.set(metrics)
    try:
        llm = cast(BaseChatModel, model)
        assert len(await generate_conversation_title(llm, "q" * 10000)) == 50
        assert len(await generate_conversation_tags(llm, "q" * 10000)) == 100
    finally:
        current_request.reset(token)
    assert metrics.values["model_invocation_count"] == 2
    assert metrics.values["llm_wait_ms"] >= 0
    assert all(len(req[-1].content) <= 4096 for _, req in model.requests)


def test_large_tool_json_has_separate_parseable_model_and_client_views():
    original = {
        "status": "success",
        "document": {
            "doc_id": "doc-7",
            "markdown": '中"' * 30_000,
            "offset": 500,
            "next_offset": 60500,
            "total_chars": 70000,
        },
    }
    result = tool_result("Document Reader", "id", original)
    assert len(result.content) <= MAX_TOOL_RESULT_CHARS
    assert len(result.content) < len(result.artifact["client_result"]) <= 40_000
    for payload in (result.content, result.artifact["client_result"]):
        assert isinstance(payload, str)
        data = json.loads(payload)
        document = data["document"]
        assert document["truncated"]
        assert document["doc_id"] == "doc-7"
        assert document["next_offset"] == 500 + len(document["markdown"])
    assert original["document"]["next_offset"] == 60500
