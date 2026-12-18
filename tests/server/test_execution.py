"""Shared API execution, provider isolation and Chat event regression tests."""

import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import pytest
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult

from esdc.configs import Config
from esdc.metrics import RequestMetrics, current_request
from esdc.server import agent_wrapper as chat
from esdc.server.cache import clear_all_caches, get_cache_stats
from esdc.server.execution import ANCILLARY_QUERY_CHARS
from esdc.server.graph_cache import GraphCache
from esdc.server.models import Message
from esdc.server.responses_events import SSE_LINE_BYTE_LIMIT
from esdc.server.runtime import ServerRuntime, active_runtime

pytestmark = pytest.mark.allow_provider_config


@pytest.fixture
def setup_chat(monkeypatch):
    config = {
        "provider_type": "openai_compatible",
        "model": "demo",
        "api_key": "test-secret",
        "name": "primary",
        "reasoning_effort": "high",
        "fallback_configs": [
            {
                "provider_type": "ollama",
                "model": "standby",
                "name": "secondary",
                "reasoning_effort": "medium",
            }
        ],
    }
    factory = Mock(side_effect=lambda *a, **kw: object())
    agent = Mock(side_effect=lambda llm, *, checkpointer: object())
    monkeypatch.setattr(Config, "get_provider_config", lambda: config)
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: None)
    monkeypatch.setattr(chat, "create_llm_from_config", factory)
    monkeypatch.setattr(chat, "create_agent", agent)
    return config, factory, agent


async def test_legacy_settings_report_migration_for_both_protocols(monkeypatch):
    from esdc.model_settings import (
        MODEL_SETTINGS_REQUIRED_MESSAGE,
        ModelConfigurationRequired,
    )
    from esdc.server import responses_wrapper

    resolve = Mock(side_effect=ModelConfigurationRequired("private configuration"))
    monkeypatch.setattr(Config, "resolve_model_task", resolve)
    chat_result = await chat.generate_response([])
    response = await responses_wrapper.generate_responses_sync("hello")
    assert chat_result["error"]["message"] == f"Error: {MODEL_SETTINGS_REQUIRED_MESSAGE}"
    assert response["error"]["message"] == MODEL_SETTINGS_REQUIRED_MESSAGE
    assert [call.args for call in resolve.call_args_list] == [("chat",), ("chat",)]


def test_graph_single_flight_eviction_and_retry(monkeypatch):
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: None)
    cache = GraphCache(capacity=2)
    models = [object() for _ in range(3)]

    def compile_graph(llm, *, checkpointer):
        assert checkpointer is None
        time.sleep(0.01)
        return object()

    factory = Mock(side_effect=compile_graph)
    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(lambda _: cache.get(models[0], factory), range(8)))
    assert factory.call_count == 1
    assert sum(reused for _, reused in results) == 7
    assert all(graph is results[0][0] for graph, _ in results)
    cache.get(models[1], factory)
    assert cache.get(models[0], factory)[1]
    cache.get(models[2], factory)
    assert not cache.get(models[1], factory)[1]
    cache.discard(models[1])
    assert not cache.get(models[1], factory)[1]
    broken = Mock(side_effect=[ValueError("bad model"), object()])
    with pytest.raises(ValueError, match="bad model"):
        cache.get(models[0], broken)
    assert not cache.get(models[0], broken)[1]
    cache.clear()
    assert not cache.get(models[0], factory)[1]


def test_graph_isolates_external_schemas_and_openterminal(monkeypatch):
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: None)
    cache = GraphCache()
    model = object()
    factory = Mock(side_effect=lambda *a, **kw: object())
    default_graph, _ = cache.get(model, factory)
    for description in ("first definition", "second definition"):
        spec = {"type": "function", "name": "client_fn", "description": description}
        graph, reused = cache.get(model, factory, [spec])
        assert not reused
        assert graph is not default_graph
        kwargs = factory.call_args.kwargs
        assert kwargs["checkpointer"] is None
        assert kwargs["external_tool_names"] == {"client_fn"}
        assert kwargs["external_tools"][0].description == description
    assert cache.get(model, factory) == (default_graph, True)
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: {"url": "sandbox"})
    assert not cache.get(model, factory)[1]
    assert not cache.get(model, factory)[1]


def test_pydantic_reasoning_and_uncached_history():
    clear_all_caches()
    messages = [
        Message(
            role="assistant",
            content="",
            reasoning_content="thinking",
            tool_calls=[
                {
                    "id": "id-1",
                    "function": {"name": "test", "arguments": '{"key": ["value"]}'},
                }
            ],
        )
    ]
    converted = chat.convert_messages_to_langchain(messages)[0]
    assert converted.additional_kwargs["reasoning_content"] == "thinking"
    converted.tool_calls[0]["args"]["key"].clear()
    again = chat.convert_messages_to_langchain(messages)[0]
    assert again.tool_calls[0]["args"]["key"] == ["value"]
    assert get_cache_stats()["json_cache_size"] == 0


async def test_shared_worker_graph_separate_options_and_requests(
    monkeypatch, setup_chat
):
    options, factory, agent = setup_chat
    event_loop_thread = threading.get_ident()
    threads = []

    def build(llm, *, checkpointer):
        threads.append(threading.get_ident())
        assert checkpointer is None
        return llm

    agent.side_effect = build
    seen = {}

    async def stream(graph, messages, config):
        rid = config["metadata"]["request_id"]
        assert config["configurable"]["thread_id"] == rid
        seen[rid] = graph
        await asyncio.sleep(0)
        yield {"type": "message_complete", "ai_message": AIMessage(messages[0].content)}

    monkeypatch.setattr(chat, "astream_agent_events", stream)
    runtime = ServerRuntime()
    token = active_runtime.set(runtime)
    try:
        results = await asyncio.gather(
            *(
                chat.generate_response(
                    [{"role": "user", "content": f"message {i}"}],
                    request_id=f"req-{i}",
                    max_output_tokens=70 if i % 2 else 80,
                    temperature=0.0,
                    reasoning_effort="low",
                )
                for i in range(8)
            )
        )
        assert factory.call_count == agent.call_count == 2
        assert event_loop_thread not in threads
        assert seen["req-0"] is not seen["req-1"]
        for i, result in enumerate(results):
            assert seen[f"req-{i}"] is seen[f"req-{i % 2}"]
            assert result["choices"][0]["message"]["content"] == f"message {i}"
        for call in factory.call_args_list:
            provider = call.args[0]
            assert provider["name"] == "primary"
            assert provider["api_key"] == "test-secret"
            assert provider["temperature"] == 0.0
            assert provider["reasoning_effort"] == "low"
            assert provider["fallback_configs"] == options["fallback_configs"]
        assert options["reasoning_effort"] == "high"
        assert "temperature" not in options["fallback_configs"][0]
    finally:
        active_runtime.reset(token)
        await runtime.aclose()


async def test_usage_completion_only_and_suffix_parity(monkeypatch, setup_chat):
    async def stream(agent, messages):
        yield {"type": "reasoning_token", "content": "find"}
        yield {"type": "token", "content": "checking"}
        yield {
            "type": "message_complete",
            "ai_message": AIMessage(
                content="checking",
                additional_kwargs={"reasoning_content": "find"},
                tool_calls=[{"name": "execute_sql", "id": "q", "args": {}}],
                usage_metadata={
                    "input_tokens": 20,
                    "output_tokens": 4,
                    "total_tokens": 24,
                },
            ),
        }
        yield {"type": "tool_result", "tool_call_id": "q", "result": "hidden"}
        yield {
            "type": "message_complete",
            "ai_message": AIMessage(
                content=[{"type": "text", "text": "answer"}],
                additional_kwargs={"reasoning_content": " result"},
                response_metadata={"prompt_eval_count": 32, "eval_count": 6},
            ),
        }
        yield {"type": "token", "content": "!"}
        yield {
            "type": "message_complete",
            "ai_message": AIMessage(
                content="! image", response_metadata={"finish_reason": "length"}
            ),
        }

    monkeypatch.setattr(chat, "astream_agent_events", stream)
    metrics = RequestMetrics(
        started=time.monotonic(), slots={}, request_id="chatcmpl-demo"
    )
    token = current_request.set(metrics)
    try:
        result = await chat.generate_response([], request_id="chatcmpl-demo")
    finally:
        current_request.reset(token)
    message = result["choices"][0]["message"]
    assert message["content"] == "checking\n\nanswer! image"
    assert message["reasoning_content"] == "find result"
    assert result["choices"][0]["finish_reason"] == "length"
    assert result["usage"] == {
        "prompt_tokens": 52,
        "completion_tokens": 10,
        "total_tokens": 62,
    }
    assert metrics.values["total_tokens"] == 62
    assert metrics.values["first_token_ms"] <= metrics.values["first_text_ms"]
    assert metrics.values["graph_setup_ms"] >= 0
    assert metrics.values["provider_setup_ms"] >= 0
    chunks = [
        json.loads(data)
        async for data in chat.generate_streaming_response([], request_id=result["id"])
    ]
    assert {chunk["id"] for chunk in chunks} == {"chatcmpl-demo"}
    for key in ("content", "reasoning_content"):
        assert (
            "".join(c["choices"][0]["delta"].get(key, "") for c in chunks)
            == message[key]
        )
    assert chunks[-1]["usage"] == result["usage"]
    assert chunks[-1]["choices"][0]["finish_reason"] == "length"
    # Outside a lifespan there is no global model or graph shared between calls.
    assert setup_chat[1].call_count == setup_chat[2].call_count == 2


async def test_large_chat_deltas_are_lossless_and_bounded(monkeypatch, setup_chat):
    text = '中⚓🚀"\\\n\x00' * 32_000

    async def stream(*args, **kwargs):
        yield {"type": "reasoning_token", "content": text}
        yield {"type": "token", "content": text}
        raise RuntimeError("provider secret")

    monkeypatch.setattr(chat, "astream_agent_events", stream)
    chunks = []
    async for raw in chat.generate_streaming_response([], model="中" * 300):
        assert len(f"data: {raw}\n\n".encode()) <= SSE_LINE_BYTE_LIMIT
        assert "provider secret" not in raw
        chunks.append(json.loads(raw))
    assert all("error" not in chunk for chunk in chunks[:-1])
    assert chunks[-1]["error"]["type"] == "server_error"
    assert chunks[-1]["error"]["message"].startswith("Error")
    chunks = [chunk["choices"][0] for chunk in chunks]
    assert chunks[-1]["finish_reason"] == "stop"
    assert chunks[-1]["delta"]["content"] == ""
    assert sum(bool(chunk["finish_reason"]) for chunk in chunks) == 1
    for key in ("reasoning_content", "content"):
        assert "".join(chunk["delta"].get(key, "") for chunk in chunks) == text


@pytest.mark.parametrize(
    ("kind", "requested", "expected"),
    [("title", None, 64), ("tags", 200, 128), ("tags", 4, 4)],
)
async def test_ancillary_skips_graph_and_limits_provider(
    monkeypatch, setup_chat, kind, requested, expected
):
    config, factory, agent = setup_chat
    config["auth_method"] = "oauth"
    config["oauth"] = {"access_token": "test-access-token"}
    sem = asyncio.Semaphore(1)
    invocations = []

    class Model:
        async def ainvoke(self, messages):
            invocations.append((messages, sem.locked()))
            return AIMessage(
                content=json.dumps({kind: "Oil"}),
                usage_metadata={
                    "input_tokens": 4,
                    "output_tokens": 3,
                    "total_tokens": 7,
                },
            )

    factory.side_effect = lambda *a, **kw: Model()
    task = f"### Task: Generate {kind}.\nUser: " + "x" * 20_000
    metrics = RequestMetrics(
        started=time.monotonic(), slots={"llm": sem}, request_id="ancillary"
    )
    token = current_request.set(metrics)
    try:
        result = await asyncio.wait_for(
            chat.generate_response(
                [{"role": "user", "content": task}], max_output_tokens=requested
            ),
            timeout=5,
        )
    finally:
        current_request.reset(token)
    assert json.loads(result["choices"][0]["message"]["content"]) == {kind: "Oil"}
    assert result["usage"]["total_tokens"] == metrics.values["total_tokens"] == 7
    assert invocations[0][1]
    assert "x" * (ANCILLARY_QUERY_CHARS + 1) not in invocations[0][0][-1].content
    assert factory.call_args.kwargs["max_output_tokens"] == expected
    effective = factory.call_args.args[0]
    assert effective["auth_method"] == "oauth"
    assert effective["oauth"] == config["oauth"]
    assert effective["reasoning_effort"] == "none"
    assert effective["fallback_configs"][0]["reasoning_effort"] == "none"
    agent.assert_not_called()


async def test_client_close_releases_upstream_stream(monkeypatch, setup_chat):
    closed = asyncio.Event()

    async def stream(*args, **kwargs):
        try:
            yield {"type": "token", "content": "one"}
            await asyncio.Event().wait()
        finally:
            closed.set()

    monkeypatch.setattr(chat, "astream_agent_events", stream)
    source = chat.generate_streaming_response([])
    assert json.loads(await anext(source))["choices"][0]["delta"]["content"] == "one"
    await source.aclose()
    assert closed.is_set()


async def test_chat_usage_survives_later_provider_failure(monkeypatch, setup_chat):
    async def stream(*args, **kwargs):
        yield {
            "type": "message_complete",
            "ai_message": AIMessage(
                content="first",
                usage_metadata={
                    "input_tokens": 2,
                    "output_tokens": 1,
                    "total_tokens": 3,
                },
            ),
        }
        raise RuntimeError("provider unavailable")

    monkeypatch.setattr(chat, "astream_agent_events", stream)
    result = await chat.generate_response([])
    chunks = [json.loads(raw) async for raw in chat.generate_streaming_response([])]
    assert chunks[-1]["usage"] == result["usage"]
    assert result["usage"]["total_tokens"] == 3
    assert chunks[-1]["error"] == result["error"]
    assert result["choices"][0]["message"]["content"] == "first"
    assert "".join(c["choices"][0]["delta"]["content"] for c in chunks) == "first"


async def test_real_graph_reuse_across_both_protocols(monkeypatch):
    """Exercise the real LangGraph updates, with no network or SQL."""
    from esdc.server import responses_wrapper as responses

    class EchoModel(BaseChatModel):
        @property
        def _llm_type(self):
            return "test-echo"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            query = next(msg.content for msg in messages if msg.type == "human")
            message = AIMessage(
                content=query,
                response_metadata={
                    "token_usage": {"prompt_tokens": 12, "completion_tokens": 3}
                },
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

    model_factory = Mock(side_effect=lambda *a, **kw: EchoModel())
    graph_factory = Mock(wraps=chat.create_agent)
    monkeypatch.setattr(Config, "get_openterminal_config", lambda: None)
    monkeypatch.setattr(
        Config, "get_provider_config", lambda: {"provider_type": "ollama"}
    )
    for wrapper in (chat, responses):
        monkeypatch.setattr(wrapper, "create_llm_from_config", model_factory)
        monkeypatch.setattr(wrapper, "create_agent", graph_factory)

    async def invoke(i):
        question = f"reserves {i}"
        if i % 2:
            result = await chat.generate_response(
                [{"role": "user", "content": question}]
            )
            assert result["choices"][0]["message"]["content"] == question
        else:
            result = await responses.generate_responses_sync(question)
            assert result["output"][-1]["content"][0]["text"] == question
        assert result["usage"]["total_tokens"] == 15

    runtime = ServerRuntime()
    token = active_runtime.set(runtime)
    try:
        await asyncio.gather(*(invoke(i) for i in range(8)))
        model_factory.assert_called_once()
        graph_factory.assert_called_once()
        assert graph_factory.call_args.kwargs["checkpointer"] is None
    finally:
        active_runtime.reset(token)
        await runtime.aclose()


async def test_native_graph_sync_skips_token_callbacks_with_protocol_parity(
    monkeypatch, setup_chat
):
    from langchain_core.messages import AIMessageChunk, ToolMessage
    from langchain_core.messages.ai import UsageMetadata
    from langchain_core.outputs import ChatGenerationChunk
    from langchain_core.runnables import RunnableConfig
    from langgraph.graph import END, START, MessagesState, StateGraph

    from esdc.server import responses_wrapper as responses

    calls = []
    requests = []
    usage: UsageMetadata = {"input_tokens": 5, "output_tokens": 2, "total_tokens": 7}

    class Model(BaseChatModel):
        @property
        def _llm_type(self):
            return "test-native"

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            calls.append("complete")
            message = AIMessage(
                content=[{"type": "text", "text": "answer 中"}],
                usage_metadata=usage,
                response_metadata={"finish_reason": "length"},
            )
            return ChatResult(generations=[ChatGeneration(message=message)])

        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            calls.append("stream")
            yield ChatGenerationChunk(message=AIMessageChunk(content="answer "))
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="中",
                    usage_metadata=usage,
                    response_metadata={"finish_reason": "length"},
                )
            )

    model = Model()

    async def agent(state, config: RunnableConfig):
        if isinstance(state["messages"][-1], ToolMessage):
            return {"messages": [await model.ainvoke(state["messages"], config)]}
        requests.append(config.get("metadata", {})["request_id"])
        # No provider callbacks for this turn, even when streaming.
        message = AIMessage(
            content="checking",
            additional_kwargs={"reasoning_content": "plan"},
            tool_calls=[{"name": "SQL Executor", "id": "q", "args": {}}],
            usage_metadata=usage,
        )
        return {"messages": [message]}

    def tools(state):
        result = ToolMessage(
            content="short", tool_call_id="q", artifact={"client_result": "full"}
        )
        return {"messages": [result]}

    graph = (
        StateGraph(MessagesState)
        .add_node("agent", agent)
        .add_node("tools", tools)
        .add_edge(START, "agent")
        .add_conditional_edges(
            "agent", lambda s: "tools" if s["messages"][-1].tool_calls else END
        )
        .add_edge("tools", "agent")
        .compile()
    )
    for wrapper in (chat, responses):
        monkeypatch.setattr(wrapper, "create_llm_from_config", setup_chat[1])
        monkeypatch.setattr(wrapper, "create_agent", Mock(return_value=graph))

    messages = [{"role": "user", "content": "question"}]
    answer = await chat.generate_response(messages, request_id="chat")
    result = await responses.generate_responses_sync("question", request_id="resp")
    assert requests == ["chat", "resp"]
    assert calls == ["complete", "complete"]
    assert answer["usage"]["total_tokens"] == result["usage"]["total_tokens"] == 14
    assert answer["choices"][0]["finish_reason"] == "length"
    message = answer["choices"][0]["message"]
    assert message["content"] == "checking\n\nanswer 中"
    assert message["reasoning_content"] == "plan"
    reasoning, intro, call, output, final = result["output"]
    assert reasoning["summary"][0]["text"] == "plan"
    assert intro["content"][0]["text"] == "checking"
    assert call["call_id"] == output["call_id"] == "q"
    assert output["output"][0]["text"] == "full"
    assert final["content"][0]["text"] == "answer 中"
    assert final["content"][0]["annotations"][0]["resource_type"] == "sql_query"
    assert result["status"] == "incomplete"

    chunks = [json.loads(d) async for d in chat.generate_streaming_response(messages)]
    frames = [
        json.loads(frame.splitlines()[1][6:])
        async for frame in responses.generate_responses_stream("question")
    ]
    assert calls == ["complete", "complete", "stream", "stream"]
    assert chunks[-1]["usage"] == answer["usage"]
    for key in ("content", "reasoning_content"):
        assert (
            "".join(c["choices"][0]["delta"].get(key, "") for c in chunks)
            == message[key]
        )
    streamed = frames[-1]["response"]
    assert streamed["usage"] == result["usage"]
    assert streamed["status"] == result["status"]
    for item, other in zip(result["output"], streamed["output"], strict=True):
        assert item == {**other, "id": item["id"]}

    async def adapter(agent, messages):
        yield {"type": "token", "content": "custom adapter"}

    monkeypatch.setattr(chat, "astream_agent_events", adapter)
    custom = await chat.generate_response(messages)
    assert custom["choices"][0]["message"]["content"] == "custom adapter"


async def test_non_native_graph_keeps_v2_callbacks(setup_chat):
    class Adapter:
        async def astream_events(self, inputs, config, version):
            assert version == "v2"
            yield {"event": "on_chat_model_end", "data": {"output": AIMessage("ok")}}

    setup_chat[2].side_effect = lambda *args, **kwargs: Adapter()
    result = await chat.generate_response([])
    assert result["choices"][0]["message"]["content"] == "ok"
