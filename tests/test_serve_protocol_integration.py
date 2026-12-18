"""Exercise the real HTTP adapters, provider, LangGraph and SSE using local replies."""

import asyncio
import json
import re
from collections import Counter
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest

from esdc.chat.tool_registry import provider_tool_name
from esdc.configs import Config
from esdc.model_settings import ModelTarget, TaskAssignment
from esdc.server.app import create_app

pytestmark = pytest.mark.allow_provider_config


@pytest.fixture(autouse=True)
def local_provider(monkeypatch, isolated_config):
    monkeypatch.delenv("ESDC_SERVE_WARM_EMBEDDINGS", raising=False)
    monkeypatch.delenv("ESDC_SERVE_WARM_PROVIDERS", raising=False)
    Config.save_model_assignment(
        "chat",
        TaskAssignment(mode="model", target=ModelTarget("local", "local-fixture")),
        new_connections={
            "local": {
                "type": "openai_compatible",
                "api_key": "local-only",
                "base_url": "http://127.0.0.1:1/v1",
            }
        },
    )


@asynccontextmanager
async def _client():
    app = create_app()
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client,
    ):
        yield client


def _mock_model(monkeypatch, reply):
    from langchain_core.messages import AIMessage, AIMessageChunk
    from langchain_core.outputs import ChatGeneration, ChatGenerationChunk, ChatResult
    from langchain_openai import ChatOpenAI

    from esdc.providers.openai_compatible import OpenAICompatibleProvider

    async def chunks(self, messages, *args, **kwargs):
        yield ChatGenerationChunk(message=AIMessageChunk(**reply(kwargs)))

    async def generate(self, messages, *args, **kwargs):
        return ChatResult(
            generations=[ChatGeneration(message=AIMessage(**reply(kwargs)))]
        )

    monkeypatch.setattr(
        OpenAICompatibleProvider, "get_context_length_from_api", lambda *a, **k: 65536
    )
    monkeypatch.setattr(ChatOpenAI, "_astream", chunks)
    monkeypatch.setattr(ChatOpenAI, "_agenerate", generate)


def _events(response):
    assert response.text.count("data: [DONE]") == 1
    return [
        json.loads(line[6:])
        for line in response.text.splitlines()
        if line.startswith("data: ") and line != "data: [DONE]"
    ]


@pytest.mark.parametrize("composite", [False, True])
async def test_openai_sdk_defaults_and_stream_accumulation(monkeypatch, composite):
    """Exercise SDK parsing and assembly as well as the raw wire format."""
    from openai import AsyncOpenAI

    text = "Cadangan nasional 測試"
    _mock_model(monkeypatch, lambda _: {"content": text})
    settings = Config.get_iris_config() | {"composite_routing": composite}
    monkeypatch.setattr(Config, "get_iris_config", lambda: settings)
    # This provider emits prose without a tool call. A guarded factual route
    # must suppress it in both final messages and live deltas.
    expected = (
        "Belum dapat dipastikan. Bukti yang belum terverifikasi: "
        "data laporan untuk periode yang diminta."
        if composite
        else text
    )
    prompt = "berapa cadangan nasional?"
    async with _client() as client:
        sdk = AsyncOpenAI(
            base_url="http://local/v1", api_key="local", http_client=client
        )
        response = await sdk.responses.create(input=prompt, model="iris")
        assert response.output_text == expected
        async with sdk.responses.stream(input=prompt, model="iris") as stream:
            assert (await stream.get_final_response()).output_text == expected

        async with sdk.chat.completions.stream(
            model="iris", messages=[{"role": "user", "content": prompt}]
        ) as chat:
            message = (await chat.get_final_completion()).choices[0].message
            assert message.role == "assistant" and message.content == expected

        legacy = await client.post("/v1/responses", json={"input": prompt})
        assert _events(legacy)[-1]["type"] == "response.completed"
        if composite:
            assert text not in legacy.text and expected in legacy.text


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("window", [65536, 4096])
async def test_concurrent_protocols_with_isolated_inputs_and_shared_runtime(
    monkeypatch,
    window,
    composite,
):
    """Mock only the provider transport. No external API or user DB is needed."""
    model = "local-fixture"
    settings = Config.get_iris_config() | {"composite_routing": composite}
    monkeypatch.setattr(Config, "get_iris_config", lambda: settings)
    seen = Counter()
    received = {}

    def discovery(self, request):
        assert request.url.path == "/v1/models"
        seen["models"] += 1
        return httpx.Response(
            200,
            json={
                "object": "list",
                "data": [{"id": model, "object": "model", "max_model_len": window}],
            },
        )

    async def completion(self, request):
        if request.url.path == "/v1/models":
            return discovery(self, request)
        assert request.url.path == "/v1/chat/completions"
        payload = json.loads(request.content)
        names = [tool["function"]["name"] for tool in payload["tools"]]
        assert provider_tool_name("simple_data_query") in names
        assert all(re.fullmatch(r"[A-Za-z0-9_-]{1,64}", name) for name in names)
        prompts = [m["content"] for m in payload["messages"] if m["role"] == "user"]
        assert len(prompts) == 1
        tag = prompts[0].split()[-1]
        if int(tag[3:]) >= 4:
            assert any(
                m["role"] == "system" and f"instruction-{tag}" in m["content"]
                for m in payload["messages"]
            )
        received[tag] = payload.get("max_completion_tokens", payload.get("max_tokens"))
        seen["responses"] += 1
        await asyncio.sleep(0)
        content = f"answer-{tag}-中"
        shared = {"id": f"chatcmpl-{tag}", "created": 1, "model": model}
        if payload.get("stream"):
            chunks = [
                {"role": "assistant", "content": content[:4]},
                {"content": content[4:]},
                {},
            ]
            lines = []
            for delta in chunks:
                choice = {
                    "index": 0,
                    "delta": delta,
                    "finish_reason": None if delta else "stop",
                }
                event = {
                    **shared,
                    "object": "chat.completion.chunk",
                    "choices": [choice],
                }
                lines.append(f"data: {json.dumps(event)}\n\n")
            return httpx.Response(
                200,
                content="".join(lines) + "data: [DONE]\n\n",
                headers={"content-type": "text/event-stream"},
            )
        return httpx.Response(
            200,
            json={
                **shared,
                "object": "chat.completion",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": content},
                        "finish_reason": "stop",
                    }
                ],
            },
        )

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", discovery)
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", completion)
    if window == 4096:
        monkeypatch.setenv("ESDC_SERVE_WARM_PROVIDERS", "true")
    async with _client() as client:
        assert seen == ({"models": 1} if window == 4096 else {})

        async def run(i):
            prompt = f"berapa cadangan nasional? req{i}"
            chat = i % 2 == 0
            stream = i % 4 < 2
            url = "/v1/chat/completions" if chat else "/v1/responses"
            cap = 77 if i < 4 else 8192
            messages = [{"role": "user", "content": prompt}]
            if i >= 4:
                messages.insert(
                    0, {"role": "developer", "content": f"instruction-req{i}"}
                )
            body = (
                {
                    "messages": messages,
                    ("max_tokens" if stream else "max_completion_tokens"): cap,
                }
                if chat
                else {"input": prompt if i < 4 else messages, "max_output_tokens": cap}
            )
            response = await client.post(url, json={**body, "stream": stream})
            assert response.status_code == 200, response.text
            if stream:
                events = _events(response)
                if chat:
                    roles = [e["choices"][0]["delta"].get("role") for e in events]
                    assert roles == ["assistant"] + [None] * (len(events) - 1)
                    answer = "".join(
                        event["choices"][0]["delta"].get("content") or ""
                        for event in events
                    )
                else:
                    assert events[-1]["type"] == "response.completed", events
                    assert (
                        events[-1]["response"]["id"] == response.headers["X-Request-ID"]
                    )
                    answer = "".join(
                        e["delta"]
                        for e in events
                        if e["type"] == "response.output_text.delta"
                    )
            else:
                result = response.json()
                assert result["id"] == response.headers["X-Request-ID"]
                answer = (
                    result["choices"][0]["message"]["content"]
                    if chat
                    else result["output"][-1]["content"][0]["text"]
                )
            if composite:
                assert answer.startswith("Belum dapat dipastikan."), response.text
                assert "answer-req" not in response.text
            else:
                assert answer == f"answer-req{i}-中", response.text
            assert received[f"req{i}"] == min(cap, window // 4)

        await asyncio.gather(*(run(i) for i in range(8)))
    assert seen == {"models": 1, "responses": 8}


@pytest.mark.parametrize("stream", [True, False])
async def test_client_handoff_and_real_sql_in_same_batch(
    stream, monkeypatch, seeded_database
):
    """Verify IDs after dispatch, through both protocol serialization paths."""
    from dataclasses import replace

    from esdc.chat.query_classifier import route_query

    # Normal factual routes omit arbitrary client tools. Explicitly authorize
    # this mixed batch so both calls are bound and dispatched by the real graph.
    def mixed_route(*args, **kwargs):
        route = route_query(*args, **kwargs)
        return replace(route, allowed_tools=(*route.allowed_tools, "client_fn"))

    monkeypatch.setattr("esdc.chat.agent.route_query", mixed_route)
    calls = [
        {"id": "client-call", "name": "client_fn", "args": {}},
        {
            "id": "sql-call",
            "name": provider_tool_name("execute_sql"),
            "args": {
                "query": (
                    "SELECT field_name FROM project_resources "
                    "WHERE field_name ILIKE '%Beta%' "
                    "AND NOT current_setting('enable_external_access')"
                )
            },
        },
    ]
    invocations = []

    def reply(options) -> dict[str, Any]:
        names = [t["function"]["name"] for t in options["tools"]]
        assert provider_tool_name("execute_sql") in names
        assert "client_fn" in names
        invocations.append(True)
        if len(invocations) > 1:
            return {"content": "unexpected extra invocation"}
        return {"content": "", "tool_calls": calls}

    _mock_model(monkeypatch, reply)
    async with _client() as client:
        response = await client.post(
            "/v1/responses",
            json={
                "input": "Berapa produksi minyak lapangan Beta?",
                "tools": [
                    {
                        "type": "function",
                        "name": "client_fn",
                        "description": "Client lookup",
                        "parameters": {"type": "object", "properties": {}},
                    }
                ],
                "stream": stream,
            },
        )
    assert response.status_code == 200
    if stream:
        events = _events(response)
        assert events[-1]["type"] == "response.completed", events
        result = events[-1]["response"]
        for event in events:
            if event["type"] == "response.output_item.done":
                assert (
                    result["output"][event["output_index"]]["id"] == event["item"]["id"]
                )
    else:
        result = response.json()
    assert len(invocations) == 1, result
    items = result["output"]
    assert [i["call_id"] for i in items if i["type"] == "function_call"] == [
        "client-call",
        "sql-call",
    ]
    outputs = [i for i in items if i["type"] == "function_call_output"]
    assert len(outputs) == 1 and outputs[0]["call_id"] == "sql-call"
    assert outputs[0]["source"]["resource_type"] == "sql_query"
    block = outputs[0]["output"][0]
    assert block["type"] == "input_text"
    assert "Field Beta" in block["text"] and "Field Alpha" not in block["text"]


@pytest.mark.parametrize("stream", [False, True])
async def test_parallel_sql_citations_match_each_call(monkeypatch, tmp_path, stream):
    import duckdb

    path = tmp_path / "views.duckdb"
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: path)
    monkeypatch.setenv("ESDC_SQL_CACHE_TTL", "0" if stream else "3600")
    with duckdb.connect(str(path)) as conn:
        conn.execute("CREATE TABLE project_resources AS SELECT 42 AS total")
        conn.execute("CREATE VIEW wa_resources AS SELECT * FROM project_resources")

    calls = [
        {
            "id": table,
            "name": provider_tool_name("execute_sql"),
            "args": {"query": f"SELECT total FROM {table} /* FROM field_resources */"},
        }
        for table in ("wa_resources", "project_resources")
    ]
    replies = iter([{"content": "", "tool_calls": calls}, {"content": "42"}])
    _mock_model(monkeypatch, lambda _: next(replies))
    async with _client() as client:
        response = await client.post(
            "/v1/responses",
            json={"input": "Berapa produksi minyak lapangan Beta?", "stream": stream},
        )
    result = _events(response)[-1]["response"] if stream else response.json()
    assert result["status"] == "completed", result
    items = result["output"]
    outputs = [item for item in items if item["type"] == "function_call_output"]
    expected = ["wa_resources", "project_resources"]
    assert [item["call_id"] for item in outputs] == expected
    assert [item["source"]["resource_id"] for item in outputs] == expected
    annotations = items[-1]["content"][0]["annotations"]
    assert [a["resource_id"] for a in annotations] == expected


@pytest.mark.parametrize("stream", [False, True])
async def test_factual_query_uses_chat_table_and_cites_its_result(
    monkeypatch, tmp_path, stream
):
    import duckdb

    path = tmp_path / "chat.duckdb"
    monkeypatch.setattr(Config, "get_chat_db_path", lambda: path)
    with duckdb.connect(str(path)) as conn:
        conn.execute("""
            CREATE TABLE nkri_resources AS
            SELECT * FROM (VALUES
                (2023, '2. Middle Value', 700, 3),
                (2024, '2. Middle Value', 100, 5),
                (2024, '2. Middle Value', 125, 6),
                (2024, '3. High Value', 900, 9)
            ) AS r(report_year, uncert_level, res_oc, res_an)
        """)
    turns = []

    def reply(options):
        turns.append([t["function"]["name"] for t in options["tools"]])
        if len(turns) == 1:
            return {
                "content": "premature estimate",
                "additional_kwargs": {"reasoning_content": "premature reasoning"},
                "tool_calls": [
                    {
                        "name": "simple_data_query",
                        "id": "national",
                        "args": {"query_type": "reserves", "entity_level": "national"},
                    }
                ],
            }
        return {"content": "See the table."}

    _mock_model(monkeypatch, reply)
    async with _client() as client:
        response = await client.post(
            "/v1/responses",
            json={"input": "Berapa cadangan nasional?", "stream": stream},
        )
    result = _events(response)[-1]["response"] if stream else response.json()
    assert result["status"] == "completed", result
    assert len(turns) == 2 and "simple_data_query" in turns[0]
    assert "premature" not in response.text
    call, output, message = result["output"]
    assert message["content"][0]["text"] == "See the table."
    assert call["call_id"] == output["call_id"] == "national"
    data = json.loads(output["output"][0]["text"])
    assert data["report_year"] == 2024 and data["uncertainty"] == "2P (P50/Mid)"
    assert data["results"] == [
        {"report_year": 2024, "reserves_mstb": 225, "reserves_bscf": 11}
    ]
    source = {"resource_type": "sql_query", "resource_id": "nkri_resources"}
    assert output["source"] == source
    (detailed,) = output["sources"]
    assert source.items() <= detailed.items()
    assert detailed["period"] == 2024 and detailed["revision"]
    assert detailed["filters"]["uncertainty"] == "2P (P50/Mid)"
    assert message["content"][0]["annotations"] == [
        {"type": "source_citation", **source}
    ]


@pytest.mark.parametrize("stream", [False, True])
async def test_revision_sources_and_follow_up_through_responses(
    tmp_path, monkeypatch, stream
):
    from esdc.chat.domain_knowledge.instance_graph import InstanceGraphManager
    from tests.knowledge.test_revision_evidence import (
        QUESTION,
        revision_dialogue,
        seed_revision,
    )

    ids, docs, _ = seed_revision(tmp_path, monkeypatch)
    replies = iter(revision_dialogue(ids, docs))

    def reply(_):
        msg = next(replies)
        return {"content": msg.content, "tool_calls": msg.tool_calls}

    _mock_model(monkeypatch, reply)

    async def send(history):
        response = await client.post(
            "/v1/responses", json={"input": history, "stream": stream}
        )
        assert response.status_code == 200, response.text
        result = _events(response)[-1]["response"] if stream else response.json()
        assert result["status"] == "completed", result
        return result["output"]

    InstanceGraphManager.reset_for_tests()
    try:
        async with _client() as client:
            user = {"role": "user", "content": QUESTION}
            output = await send([user])
            answer = output[-1]["content"][0]
            assert "Realisasi: 6" in answer["text"]
            refs = answer["annotations"]
            assert any(ref.get("rel") == "REVISES" for ref in refs)
            assert {
                ref["doc_id"]
                for ref in refs
                if ref.get("start_page") == 2 and ref.get("quote_sha256")
            } == set(docs)
            assert any(ref.get("query_sha256") and ref.get("revision") for ref in refs)
            follow = await send(
                [user, *output, {"role": "user", "content": "Apa pengecualiannya?"}]
            )
            clause = follow[-1]["content"][0]
            assert clause["text"] == "Tunda saat banjir."
            assert {ref["doc_id"] for ref in clause["annotations"]} == {docs[1]}
    finally:
        InstanceGraphManager.reset_for_tests()


async def test_same_client_tool_name_different_schemas(monkeypatch):
    """A shared graph must never bind another caller's client tool definition."""

    def reply(options):
        matches = [
            t["function"]
            for t in options["tools"]
            if t["function"]["name"] == "client_lookup"
        ]
        assert len(matches) == 1
        return {"content": ",".join(matches[0]["parameters"]["properties"])}

    _mock_model(monkeypatch, reply)
    async with _client() as client:

        async def ask(field):
            tool = {
                "type": "function",
                "name": "client_lookup",
                "description": "Client lookup",
                "parameters": {
                    "type": "object",
                    "properties": {field: {"type": "string"}},
                    "required": [field],
                },
            }
            response = await client.post(
                "/v1/responses",
                json={"input": "help", "stream": False, "tools": [tool]},
            )
            result = response.json()
            assert result["output"][-1]["content"][0]["text"] == field, result

        await asyncio.gather(ask("province"), ask("district"))
        await asyncio.gather(ask("district"), ask("province"))


@pytest.mark.parametrize("chat", [True, False])
async def test_provider_timeout_is_not_a_successful_answer(monkeypatch, chat):
    def timeout(options):
        raise asyncio.TimeoutError

    _mock_model(monkeypatch, timeout)
    url = "/v1/chat/completions" if chat else "/v1/responses"
    prompt = "Berapa cadangan nasional?"
    body = (
        {"messages": [{"role": "user", "content": prompt}]}
        if chat
        else {"input": prompt}
    )
    async with _client() as client:
        sync = await client.post(url, json={**body, "stream": False})
        assert sync.status_code == 504
        streamed = await client.post(url, json={**body, "stream": True})
        terminal = _events(streamed)[-1]
        error = terminal if chat else terminal["response"]
        assert error["error"]["type"] == "timeout"


@pytest.mark.parametrize("composite", [False, True])
@pytest.mark.parametrize("chat", [False, True])
async def test_stream_failover_stops_after_the_first_visible_token(
    monkeypatch, chat, composite
):
    """Only retry an unstarted answer; a new answer would corrupt the prefix."""
    from langchain_core.messages import AIMessageChunk
    from langchain_core.outputs import ChatGenerationChunk
    from langchain_openai import ChatOpenAI

    from esdc.metrics import current_request
    from esdc.providers.openai_compatible import OpenAICompatibleProvider

    settings = Config.get_iris_config() | {"composite_routing": composite}
    monkeypatch.setattr(Config, "get_iris_config", lambda: settings)
    Config.save_model_assignment(
        "chat",
        TaskAssignment(
            mode="model",
            target=ModelTarget("local", "local-fixture"),
            fallbacks=(ModelTarget("local", "backup"),),
        ),
    )
    monkeypatch.setattr(
        OpenAICompatibleProvider, "get_context_length_from_api", lambda *a, **kw: 65536
    )
    attempts = []
    requests = []

    async def stream(self, messages, *args, **kwargs):
        requests.append(current_request.get())
        attempts.append(self.model_name)
        if self.model_name == "local-fixture":
            if partial:
                yield ChatGenerationChunk(message=AIMessageChunk(content="prefix"))
            raise RuntimeError("upstream failure")
        yield ChatGenerationChunk(message=AIMessageChunk(content="backup answer"))

    monkeypatch.setattr(ChatOpenAI, "_astream", stream)
    prompt = "berapa cadangan nasional?"
    url = "/v1/chat/completions" if chat else "/v1/responses"
    body = (
        {"messages": [{"role": "user", "content": prompt}]}
        if chat
        else {"input": prompt}
    )
    async with _client() as client:
        for partial in (False, True, False):
            attempts.clear()
            response = await client.post(url, json={**body, "stream": True})
            events = _events(response)
            if chat:
                assert ("error" in events[-1]) == partial
                text = "".join(e["choices"][0]["delta"]["content"] for e in events)
            else:
                result = events[-1]["response"]
                if composite and partial:
                    assert result["error"]["type"] == "server_error"
                    assert not result["output"]
                    text = ""
                else:
                    assert result["status"] == (
                        "incomplete" if partial else "completed"
                    )
                    text = result["output"][0]["content"][0]["text"]
            if composite:
                assert (
                    "prefix" not in response.text
                    and "backup answer" not in response.text
                )
                if not partial:
                    assert text.startswith("Belum dapat dipastikan.")
            else:
                assert text == ("prefix" if partial else "backup answer")
            assert attempts == (
                ["local-fixture"] if partial else ["local-fixture", "backup"]
            )
            metrics = requests[-1].values
            assert metrics["provider_failure_count"] == 1
            assert metrics["model_invocation_count"] == len(attempts)
