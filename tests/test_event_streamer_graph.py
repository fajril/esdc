"""Exercise node-level correlation with real LangGraph v2 callbacks."""

from langchain_core.language_models.fake_chat_models import (
    FakeListChatModel,
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph

from esdc.chat.event_streamer import astream_agent_events


class _State(MessagesState):
    context_metadata: dict
    external_handoff: bool


def _call(name, call_id):
    return {"name": name, "args": {}, "id": call_id, "type": "tool_call"}


async def test_node_ids_and_client_payloads_supersede_provider_and_tool_callbacks():
    calls = [
        _call("client_fn", "accepted"),
        _call("not_allowed", "blocked"),
        _call("SQL Executor", "failed"),
        _call("SQL Executor", "success"),
        _call("client_fn", "over_quota"),
    ]
    response = AIMessage(
        content="",
        tool_calls=[{**call, "id": None} for call in calls],
        additional_kwargs={"reasoning_content": "planning"},
        response_metadata={"prompt_eval_count": 10, "eval_count": 2},
        usage_metadata={"input_tokens": 10, "output_tokens": 2, "total_tokens": 12},
        id="provider-msg",
    )
    model = FakeMessagesListChatModel(responses=[response])

    @tool("SQL Executor")
    async def sql() -> str:
        """Emit a raw callback distinct from the node's client payload."""
        return "raw observation"

    async def agent(state, config: RunnableConfig):
        raw = await model.ainvoke(state["messages"], config=config)
        return {
            "messages": [raw.model_copy(update={"tool_calls": calls})],
            "context_metadata": {"round": 1},
        }

    async def tools(state, config: RunnableConfig):
        await sql.ainvoke({}, config=config)
        return {
            "messages": [
                ToolMessage(
                    content="unavailable", tool_call_id="blocked", status="error"
                ),
                ToolMessage(content="failed", tool_call_id="failed", status="error"),
                ToolMessage(
                    content='{"truncated":true}',
                    tool_call_id="success",
                    artifact={"client_result": '{"rows":[1,2]}'},
                ),
                ToolMessage(content="limit", tool_call_id="over_quota", status="error"),
            ],
            "external_handoff": True,
        }

    graph = (
        StateGraph(_State)
        .add_node("manage_context", lambda state: {"context_metadata": {"round": 0}})
        .add_node("agent", agent)
        .add_node("tools", tools)
        .add_edge(START, "manage_context")
        .add_edge("manage_context", "agent")
        .add_edge("agent", "tools")
        .add_edge("tools", END)
        .compile()
    )
    events = [e async for e in astream_agent_events(graph, [HumanMessage("hello")])]
    assert [e["metadata"] for e in events if e["type"] == "context_metadata"] == [
        {"round": 0},
        {"round": 1},
    ]
    assert [e["type"] for e in events] == [
        "context_metadata",
        "context_metadata",
        "reasoning_token",
        "message_complete",
        "tool_result",
        "tool_result",
        "tool_result",
        "tool_result",
        "external_tool_call",
    ]
    assert events[2]["content"] == "planning"
    message = events[3]["ai_message"]
    assert message.tool_calls == calls
    assert message.id == response.id
    assert message.response_metadata == response.response_metadata
    assert message.usage_metadata == response.usage_metadata
    assert [
        (e["tool_call_id"], e["tool_name"], e["result"], e["status"])
        for e in events[4:-1]
    ] == [
        ("blocked", "not_allowed", "unavailable", "error"),
        ("failed", "SQL Executor", "failed", "error"),
        ("success", "SQL Executor", '{"rows":[1,2]}', "success"),
        ("over_quota", "client_fn", "limit", "error"),
    ]
    assert events[-1]["tool_call_id"] == "accepted"
    assert events[-1]["tool_name"] == "client_fn"


async def test_reordered_and_repeated_results_cannot_steal_another_call_id():
    calls = [_call("SQL Executor", "a"), _call("Entity Resolver", "b")]
    marker = "[EXTERNAL_TOOL_CALL:client_fn]"
    results = [
        ToolMessage(content=marker, tool_call_id="b"),
        ToolMessage(content="duplicate", tool_call_id="b"),
        ToolMessage(content="orphan", tool_call_id="other"),
        ToolMessage(content="row", tool_call_id="a"),
    ]
    graph = (
        StateGraph(_State)
        .add_node(
            "agent", lambda state: {"messages": [AIMessage("", tool_calls=calls)]}
        )
        .add_node(
            "tools", lambda state: {"messages": results, "external_handoff": False}
        )
        .add_edge(START, "agent")
        .add_edge("agent", "tools")
        .add_edge("tools", END)
        .compile()
    )
    complete, *events = [e async for e in astream_agent_events(graph, [])]
    assert complete["type"] == "message_complete"
    assert [
        (e["type"], e["tool_call_id"], e["tool_name"], e["result"]) for e in events
    ] == [
        ("tool_result", "b", "Entity Resolver", marker),
        ("tool_result", "a", "SQL Executor", "row"),
    ]


async def test_serial_tool_budget_and_streamed_synthesis():
    """Exercise all 50 pairs after graph startup, including a provider failover."""
    model = FakeListChatModel(responses=["fail"], error_on_chunk_number=0)
    fallback = FakeListChatModel(responses=["OK"])

    async def agent(state, config: RunnableConfig):
        count = sum(isinstance(m, ToolMessage) for m in state["messages"])
        if count == 50:
            answer = await model.with_fallbacks([fallback]).ainvoke(
                state["messages"], config=config
            )
        else:
            answer = AIMessage("", tool_calls=[_call("SQL Executor", str(count))])
        return {"messages": [answer], "context_metadata": {"round": count}}

    def tools(state):
        call_id = state["messages"][-1].tool_calls[0]["id"]
        return {"messages": [ToolMessage(content="row", tool_call_id=call_id)]}

    graph = (
        StateGraph(_State)
        .add_node("init", lambda state: {})
        .add_node("manage_context", lambda state: {})
        .add_node("query_classification", lambda state: {})
        .add_node("agent", agent)
        .add_node("tools", tools)
        .add_edge(START, "init")
        .add_edge("init", "manage_context")
        .add_edge("manage_context", "query_classification")
        .add_edge("query_classification", "agent")
        .add_conditional_edges(
            "agent", lambda s: "tools" if s["messages"][-1].tool_calls else END
        )
        .add_edge("tools", "agent")
        .compile()
    )
    # The graph's final history may have the same run name as its agent node.
    config = RunnableConfig(run_name="agent", configurable={"thread_id": "a"})
    events = [
        e async for e in astream_agent_events(graph, [HumanMessage("hello")], config)
    ]
    assert [e["tool_call_id"] for e in events if e["type"] == "tool_result"] == [
        str(i) for i in range(50)
    ]
    assert sum(e["type"] == "message_complete" for e in events) == 51
    assert events[-4:-1] == [
        {"type": "token", "content": "O"},
        {"type": "token", "content": "K"},
        {"type": "context_metadata", "metadata": {"round": 50}},
    ]
    assert events[-1]["ai_message"].content == "OK"


async def test_closing_stream_after_first_token_closes_the_source():
    class Source:
        closed = False

        async def astream_events(self, *args, **kwargs):
            try:
                yield {"event": "on_llm_stream", "data": {"chunk": "first"}}
            finally:
                self.closed = True

    source = Source()
    stream = astream_agent_events(source, [])
    assert await anext(stream) == {"type": "token", "content": "first"}
    await stream.aclose()
    assert source.closed
