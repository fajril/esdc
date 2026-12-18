"""Exercise both Responses adapters with a deterministic provider event stream."""

import asyncio
import json
import logging
from typing import Any
from unittest.mock import AsyncMock, Mock

import pytest
from langchain_core.messages import AIMessage

from esdc.server import responses_wrapper as wrapper
from esdc.server.cache import get_cache_stats
from esdc.server.responses_events import SSE_LINE_BYTE_LIMIT
from esdc.server.responses_models import ResponseInputItem

pytestmark = pytest.mark.allow_provider_config


@pytest.fixture
def provider(monkeypatch):
    """Run the real request preparation with fake model and agent factories."""
    monkeypatch.setattr(
        wrapper.Config, "get_provider_config", lambda: {"model": "fake"}
    )
    monkeypatch.setattr(wrapper.Config, "get_openterminal_config", lambda: None)
    model = Mock(return_value=object())
    monkeypatch.setattr(wrapper, "create_llm_from_config", model)
    monkeypatch.setattr(wrapper, "create_agent", Mock(return_value=object()))
    return model


def _source(monkeypatch, *events):
    async def source(agent, messages, config):
        for event in events:
            if isinstance(event, Exception):
                raise event
            yield event

    monkeypatch.setattr(wrapper, "astream_agent_events", source)


def _complete(content="", **kwargs):
    return {
        "type": "message_complete",
        "ai_message": AIMessage(content=content, **kwargs),
    }


async def _stream(text: str | list[ResponseInputItem] = "hello", **options):
    """Check every wire frame, including lifecycle and terminal snapshots."""
    events = []
    async for frame in wrapper.generate_responses_stream(text, **options):
        assert len(frame.encode("utf-8")) <= SSE_LINE_BYTE_LIMIT
        header, data, end, blank = frame.split("\n")
        assert end == blank == ""
        assert data.startswith("data: ")
        event = json.loads(data[6:])
        assert header == f"event: {event['type']}"
        assert event["sequence_number"] == len(events) + 1
        events.append(event)

    assert events[0]["type"] == "response.created"
    assert events[-1]["type"] in (
        "response.completed",
        "response.failed",
        "response.incomplete",
    )
    assert sum("response" in event for event in events) == 2
    response = events[-1]["response"]
    for field in ("created_at", "model", "id"):
        assert events[0]["response"][field] == response[field]
    assert events[-1]["type"] == f"response.{response['status']}"
    for kind in ("response.output_item.added", "response.output_item.done"):
        items = [e for e in events if e["type"] == kind]
        assert [e["output_index"] for e in items] == list(range(len(items)))
        assert [e["item"]["id"] for e in items] == [
            item["id"] for item in response["output"]
        ]
    for event in events:
        if "item_id" in event:
            assert event["item_id"] == response["output"][event["output_index"]]["id"]
    return events


def _deltas(events, kind):
    return "".join(e["delta"] for e in events if e["type"] == f"response.{kind}.delta")


def test_tool_history_is_request_local():
    history = [
        {
            "type": "function_call",
            "id": "fc_item",
            "call_id": "call_1",
            "name": "notify",
            "arguments": '{"recipients":["one"]}',
        },
        ResponseInputItem(type="function_call_output", call_id="call_1", output="ok"),
    ]
    before = get_cache_stats()
    call, result = wrapper.convert_responses_input_to_langchain(history)
    assert result.tool_call_id == call.tool_calls[0]["id"] == "call_1"
    call.tool_calls[0]["args"]["recipients"].clear()
    again = wrapper.convert_responses_input_to_langchain(history)[0]
    assert again.tool_calls[0]["args"]["recipients"] == ["one"]
    assert get_cache_stats() == before


async def test_mixed_handoff_round_trip_and_failed_call(monkeypatch, provider):
    from esdc.server.agent_wrapper import convert_messages_to_langchain
    from esdc.server.responses_models import ResponsesRequest

    failed = {
        "type": "tool_result",
        "tool_name": "SQL Executor",
        "tool_call_id": "local",
        "status": "error",
        "result": "query rejected",
    }
    _source(
        monkeypatch,
        _complete(
            additional_kwargs={"reasoning_content": "plan"},
            tool_calls=[
                {"id": "remote", "name": "client_fn", "args": {"x": 5}},
                {"id": "local", "name": "SQL Executor", "args": {}},
            ],
        ),
        failed,
        failed,
        {"type": "external_tool_call", "tool_call_id": "remote"},
    )
    output = (await _stream())[-1]["response"]["output"]
    assert len(output) == 4
    assert output[-1]["status"] == "failed"
    assert "source" not in output[-1]
    output.append({"type": "function_call_output", "call_id": "remote", "output": "ok"})
    request = ResponsesRequest.model_validate({"input": output})
    for messages in (
        wrapper.convert_responses_input_to_langchain(request.input),
        convert_messages_to_langchain([{"role": "assistant", "output": output}]),
    ):
        assistant, local, remote = messages
        assert assistant.additional_kwargs["reasoning_content"] == "plan"
        assert [call["id"] for call in assistant.tool_calls] == ["remote", "local"]
        assert assistant.tool_calls[0]["args"] == {"x": 5}
        assert local.tool_call_id == "local" and local.status == "error"
        assert remote.tool_call_id == "remote" and remote.content == "ok"


async def test_turns_usage_citations_and_handoff(monkeypatch, provider):
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    call = {"id": "external", "name": "notify", "args": {"message": "done"}}
    _source(
        monkeypatch,
        {"type": "reasoning_token", "content": "first"},
        {"type": "token", "content": "checking"},
        _complete(
            "checking",
            tool_calls=[{"id": "sql", "name": "SQL Executor", "args": {}}],
            usage_metadata=usage,
        ),
        {
            "type": "tool_result",
            "tool_name": "SQL Executor",
            "tool_call_id": "sql",
            "result": "42",
        },
        _complete(
            "answer",
            additional_kwargs={"reasoning_content": "second"},
            tool_calls=[call, call],
            usage_metadata=usage,
        ),
        {
            "type": "external_tool_call",
            "tool_name": "notify",
            "tool_call_id": "external",
        },
    )
    options: dict[str, Any] = {
        "request_id": "resp_x",
        "max_output_tokens": 77,
        "temperature": 0.3,
    }
    events = await _stream(**options)
    response = events[-1]["response"]
    sync = await wrapper.generate_responses_sync("hello", **options)
    assert provider.call_count == 2
    for args, kwargs in provider.call_args_list:
        assert args[0]["temperature"] == 0.3
        assert kwargs["max_output_tokens"] == 77
    assert response["id"] == sync["id"] == "resp_x"
    expected_usage = {"input_tokens": 6, "output_tokens": 4, "total_tokens": 10}
    assert response["usage"] == sync["usage"] == expected_usage
    items = response["output"]
    done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert done == items
    assert [item["type"] for item in items] == [
        "reasoning",
        "message",
        "function_call",
        "function_call_output",
        "reasoning",
        "message",
        "function_call",
    ]
    assert len({item["id"] for item in items}) == len(items)
    for streamed, collected in zip(items, sync["output"], strict=True):
        assert streamed == {**collected, "id": streamed["id"]}
    assert items[1]["content"][0]["annotations"] == []
    assert items[2]["call_id"] == items[3]["call_id"] == "sql"
    assert items[3]["source"]["resource_type"] == "sql_query"
    assert items[5]["content"][0]["annotations"] == [
        {"type": "source_citation", **items[3]["source"]}
    ]
    assert items[6]["call_id"] == "external"
    assert json.loads(items[6]["arguments"]) == call["args"]
    assert _deltas(events, "output_text") == "checkinganswer"
    assert _deltas(events, "reasoning_summary_text") == "firstsecond"


async def test_direction_changes_and_eof_flush(monkeypatch, provider):
    _source(
        monkeypatch,
        {"type": "token", "content": "pre"},
        {"type": "reasoning_token", "content": "summary"},
        {"type": "token", "content": "final"},
        {"type": "token", "content": " paragraph"},
    )
    events = await _stream()
    sync = await wrapper.generate_responses_sync("hello")
    for response in (events[-1]["response"], sync):
        first, reasoning, last = response["output"]
        assert first["content"][0]["text"] == "pre"
        assert reasoning["summary"][0]["text"] == "summary"
        assert last["content"][0]["text"] == "final paragraph"


@pytest.mark.parametrize("key,value", [("title", "A title"), ("tags", ["a", "b"])])
async def test_ancillary_uses_normal_message_events(monkeypatch, provider, key, value):
    generator = AsyncMock(return_value=value)
    monkeypatch.setattr(wrapper, f"generate_conversation_{key}", generator)
    agent = Mock()
    monkeypatch.setattr(wrapper, "create_agent", agent)
    query = f"### Task: generate a {key}\nUSER: my question"
    events = await _stream(query, model="custom")
    sync = await wrapper.generate_responses_sync(query, model="custom")
    assert generator.await_count == 2
    agent.assert_not_called()
    assert json.loads(_deltas(events, "output_text")) == {key: value}
    for response in (events[-1]["response"], sync):
        assert response["status"] == "completed"
        assert response["model"] == "custom"
        assert json.loads(response["output"][0]["content"][0]["text"]) == {key: value}


@pytest.mark.parametrize("query", ["hello", "### Task: generate a title"])
async def test_unconfigured_provider_has_single_failed_terminal(query, monkeypatch):
    monkeypatch.setattr(wrapper.Config, "get_provider_config", lambda: None)
    events = await _stream(query)
    sync = await wrapper.generate_responses_sync(query)
    assert len(events) == 2
    for response in (events[-1]["response"], sync):
        assert response["status"] == "failed"
        assert response["output"] == []
        assert response["error"]["message"] == "No provider configured"


async def test_length_limit_and_complete_suffix(monkeypatch, provider):
    usage = {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
    _source(
        monkeypatch,
        {"type": "token", "content": "one"},
        _complete(
            "one two",
            response_metadata={"finish_reason": "length"},
            usage_metadata=usage,
        ),
    )
    events = await _stream()
    assert _deltas(events, "output_text") == "one two"
    sync = await wrapper.generate_responses_sync("q")
    for response in (events[-1]["response"], sync):
        assert response["status"] == "incomplete"
        assert response["incomplete_details"] == {"reason": "max_output_tokens"}
        assert response["usage"] == usage
        assert response["output"][0]["status"] == "incomplete"
        assert response["output"][0]["content"][0]["text"] == "one two"


@pytest.mark.parametrize(
    "failure,code",
    [
        (asyncio.TimeoutError(), "timeout"),
        ({"type": "recursion_error", "message": "retry"}, "recursion_limit"),
        (RuntimeError("private data"), "server_error"),
    ],
)
async def test_partial_errors_close_the_open_item(
    monkeypatch, provider, failure, code, caplog
):
    caplog.set_level(logging.DEBUG, logger=wrapper.logger.name)
    _source(monkeypatch, {"type": "token", "content": "partial"}, failure)
    query = [ResponseInputItem(type="message", role="user", content="private data")]
    events = await _stream(query, instructions="private instructions")
    sync = await wrapper.generate_responses_sync(query)
    assert "private" not in caplog.text
    for response in (events[-1]["response"], sync):
        assert response["status"] == "incomplete"
        assert response["error"]["type"] == code
        assert response["output"][0]["status"] == "incomplete"
        assert response["output"][0]["content"][0]["text"] == "partial"


async def test_early_close_cleans_up_source_after_first_token(monkeypatch, provider):
    closed = asyncio.Event()

    async def events(agent, messages):
        try:
            yield {"type": "token", "content": "first"}
            pytest.fail("stream advanced before client asked for more")
        finally:
            closed.set()

    monkeypatch.setattr(wrapper, "astream_agent_events", events)
    stream = wrapper.generate_responses_stream("hi")
    async for frame in stream:
        if "response.output_text.delta" in frame:
            break
    await stream.aclose()
    assert closed.is_set()


async def test_large_text_reasoning_arguments_and_results(monkeypatch, provider):
    content = 'quoted"\\\n中😀\x00' * 20_000
    args = {"q": content}
    _source(
        monkeypatch,
        {"type": "reasoning_token", "content": content},
        _complete(tool_calls=[{"id": "a", "name": "search", "args": args}]),
        {"type": "tool_result", "tool_call_id": "a", "result": "\x00" * 40_000},
        _complete(content),
    )
    events = await _stream()
    assert events[-1]["type"] == "response.completed"
    assert _deltas(events, "reasoning_summary_text") == content
    assert _deltas(events, "output_text") == content
    assert json.loads(_deltas(events, "function_call_arguments")) == args
    for event in events:
        if event["type"] == "response.function_call_arguments.done":
            assert event["arguments_omitted"]
        if event["type"] == "response.output_item.added":
            assert not event["item"].get("output")
    sync = await wrapper.generate_responses_sync("hi")
    assert json.loads(sync["output"][1]["arguments"]) == args
    assert sync["output"][-1]["content"][0]["text"] == content


async def test_single_delta_for_10k_arguments_and_cjk_result(monkeypatch, provider):
    args = {"data": "x" * 10_000}
    _source(
        monkeypatch,
        _complete(tool_calls=[{"id": "a", "name": "search", "args": args}]),
        {"type": "tool_result", "tool_call_id": "a", "result": "中" * 40_000},
        _complete("final"),
    )
    events = await _stream()
    deltas = [
        e["delta"]
        for e in events
        if e["type"] == "response.function_call_arguments.delta"
    ]
    assert len(deltas) == 1
    assert json.loads(deltas[0]) == args
    items = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert items[0]["arguments"] == deltas[0]
    assert items[1]["output"][0]["text"] == "中" * 40_000
    assert events[-1]["response"]["output"][-1]["content"][0]["text"] == "final"


async def test_oversize_call_id_fails_without_publishing_a_broken_call(
    monkeypatch, provider
):
    call = {"id": "x" * SSE_LINE_BYTE_LIMIT, "name": "notify", "args": {}}
    _source(monkeypatch, _complete(tool_calls=[call]))
    events = await _stream()
    assert [event["type"] for event in events] == [
        "response.created",
        "response.failed",
    ]
