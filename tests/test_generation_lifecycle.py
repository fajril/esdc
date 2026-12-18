"""End-to-end HTTP lifecycle contracts with deterministic local generators."""

import asyncio
import json
import logging
import time
from contextvars import ContextVar
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from fastapi.testclient import TestClient

from esdc.metrics import current_request, first_token, resource_slot
from esdc.server import routes
from esdc.server.app import create_app
from esdc.server.limits import ServeLimits

CHAT = "/v1/chat/completions"
RESPONSES = "/v1/responses"
MESSAGE = {"role": "user", "content": "private request value"}


@pytest.mark.parametrize(
    ("url", "payload", "name"),
    [
        (CHAT, {"messages": [MESSAGE], "max_tokens": 20}, "generate_response"),
        (RESPONSES, {"input": "q", "max_output_tokens": 20}, "generate_responses_sync"),
    ],
)
@pytest.mark.parametrize("stream", [True, False])
async def test_options_and_full_response_survive_route(
    monkeypatch, url, payload, name, stream
):
    from esdc.server.runtime import active_runtime

    app = create_app(limits=ServeLimits(max_output_tokens=13))
    captured = []
    value = {"role": "assistant", "content": "A", "reasoning_content": "R"}

    async def generate(**kwargs):
        assert active_runtime.get() is app.state.runtime
        assert current_request.get() is not None
        captured.append(kwargs)
        return {"id": kwargs["request_id"], "choices": [{"message": value}]}

    async def events(**kwargs):
        data = json.dumps(await generate(**kwargs))
        yield data if url == CHAT else f"event: response.completed\ndata: {data}\n\n"

    if stream:
        name = (
            "generate_streaming_response"
            if url == CHAT
            else "generate_responses_stream"
        )
    monkeypatch.setattr(routes, name, events if stream else generate)
    async with app.router.lifespan_context(app):
        rt = app.state.runtime
        assert rt is not None
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://local"
        ) as client:
            response = await client.post(url, json={**payload, "stream": stream})
        assert response.status_code == 200
        assert len(captured) == 1
        assert captured[0]["request_id"] == response.headers["X-Request-ID"]
        assert captured[0]["max_output_tokens"] == 13
        assert active_runtime.get() is None and current_request.get() is None
        if stream:
            assert response.text.count("data: [DONE]") == 1
            assert response.text.endswith("data: [DONE]\n\n")
        else:
            assert response.json()["choices"][0]["message"] == value
    assert app.state.runtime is None


@pytest.mark.parametrize("url", [CHAT, RESPONSES])
@pytest.mark.parametrize("stream", [True, False])
async def test_deadline_reaches_silent_upstream(monkeypatch, url, stream):
    closed = asyncio.Event()
    started = asyncio.Event()

    async def generate(**kwargs):
        try:
            started.set()
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            closed.set()

    async def events(**kwargs):
        await generate()
        yield "unreachable"

    monkeypatch.setattr(routes, "generate_streaming_response", events)
    monkeypatch.setattr(routes, "generate_responses_stream", events)
    monkeypatch.setattr(routes, "generate_response", generate)
    monkeypatch.setattr(routes, "generate_responses_sync", generate)
    app = create_app(limits=ServeLimits(timeout=0.12))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        response = await asyncio.wait_for(
            client.post(
                url, json={"input": "q", "messages": [MESSAGE], "stream": stream}
            ),
            2,
        )
    assert started.is_set() and closed.is_set()
    if stream:
        assert "timeout" in response.text
        assert response.text.count("data: [DONE]") == 1
        if url == RESPONSES:
            assert "response.failed" in response.text
    else:
        assert response.status_code == 504


async def test_stream_admission_held_until_cleanup(monkeypatch):
    ready = asyncio.Event()
    release = asyncio.Event()
    closed = asyncio.Event()

    async def events(**kwargs):
        try:
            yield '{"id":"first"}'
            ready.set()
            await release.wait()
        finally:
            closed.set()

    monkeypatch.setattr(routes, "generate_streaming_response", events)
    app = create_app(limits=ServeLimits(max_requests=1, max_queue=0))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        body = {"messages": [MESSAGE], "stream": True}
        first = asyncio.create_task(client.post(CHAT, json=body))
        try:
            await asyncio.wait_for(ready.wait(), 2)
            second = await client.post(RESPONSES, json={"input": "q"})
            assert second.status_code == 503 and second.headers["Retry-After"]
            assert (await client.get("/v1/models")).status_code == 200
        finally:
            release.set()
            await first
        assert closed.is_set()
        assert (await client.post(CHAT, json=body)).status_code == 200


async def test_partial_output_is_preserved_on_deadline(monkeypatch):
    from esdc.server.responses_events import (
        create_output_item_done_event,
        format_sse_event,
    )

    item = {"id": "msg_1", "type": "message", "content": [{"text": "partial"}]}

    async def events(**kwargs):
        yield format_sse_event(create_output_item_done_event(1, 0, item))
        raise asyncio.TimeoutError

    monkeypatch.setattr(routes, "generate_responses_stream", events)
    app = create_app()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        response = await client.post(RESPONSES, json={"input": "q", "stream": True})
    data = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data[-1] == "[DONE]"
    end = json.loads(data[-2])
    assert end["type"] == "response.incomplete"
    assert end["sequence_number"] == 2
    assert end["response"]["output"] == [item]


async def test_timeout_while_sending_text_retains_the_open_item(monkeypatch):
    from esdc.server.responses_events import (
        create_output_text_delta_event,
        format_sse_event,
    )

    async def events(**kwargs):
        for seq, content in enumerate(("hello", "世界"), start=1):
            yield format_sse_event(
                create_output_text_delta_event(seq, 0, 0, "msg_1", content)
            )
        await asyncio.Event().wait()

    monkeypatch.setattr(routes, "generate_responses_stream", events)
    app = create_app(limits=ServeLimits(timeout=0.15))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        response = await client.post(RESPONSES, json={"input": "q", "stream": True})
    data = [
        line[6:] for line in response.text.splitlines() if line.startswith("data: ")
    ]
    assert data[-1] == "[DONE]"
    end = json.loads(data[-2])
    assert end["type"] == "response.incomplete" and end["sequence_number"] == 3
    (item,) = end["response"]["output"]
    assert item["status"] == "incomplete" and item["id"] == "msg_1"
    assert item["content"][0]["text"] == "hello世界"


@pytest.mark.parametrize("stream", [False, True])
async def test_blocked_send_cannot_hold_admission_forever(stream, monkeypatch):
    from esdc.server import limits

    closed = asyncio.Event()
    sending = asyncio.Event()
    observed = []

    async def chunks(**kwargs):
        try:
            while True:
                yield '{"message":"hello"}'
        finally:
            closed.set()

    async def receive():
        if not sending.is_set():
            sending.set()
            return {
                "type": "http.request",
                "body": json.dumps({"messages": [MESSAGE], "stream": stream}).encode(),
            }
        await asyncio.Event().wait()
        raise AssertionError("Disconnect watcher should be cancelled")

    async def send(message):
        if message["type"] == "http.response.body":
            observed.append(current_request.get())
            await asyncio.Event().wait()

    monkeypatch.setattr(routes, "generate_response", AsyncMock(return_value={"ok": 1}))
    monkeypatch.setattr(routes, "generate_streaming_response", chunks)
    monkeypatch.setattr(limits, "SEND_GRACE_SECONDS", 0.05)
    monkeypatch.setattr(routes, "SEND_GRACE_SECONDS", 0.05)
    app = create_app(limits=ServeLimits(timeout=0.15, max_requests=1, max_queue=0))
    scope = {
        "type": "http",
        "method": "POST",
        "path": CHAT,
        "query_string": b"",
        "headers": [(b"content-type", b"application/json")],
    }
    await asyncio.wait_for(app(scope, receive, send), timeout=2)
    assert observed and observed[0].values["send_timeouts"] == 1
    assert not stream or closed.is_set()
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        response = await client.post(CHAT, json={"messages": [MESSAGE]})
    assert response.status_code == 200


async def test_queued_timeout_releases_capacity(monkeypatch):
    started = asyncio.Event()
    finish = asyncio.Event()

    async def generate(**kwargs):
        started.set()
        await finish.wait()
        return {}

    monkeypatch.setattr(routes, "generate_response", generate)
    app = create_app(
        limits=ServeLimits(max_requests=1, max_queue=1, queue_timeout=0.02)
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        body = {"messages": [MESSAGE]}
        first = asyncio.create_task(client.post(CHAT, json=body))
        try:
            await asyncio.wait_for(started.wait(), 2)
            queued = await client.post(CHAT, json=body)
            assert queued.status_code == 503
        finally:
            finish.set()
            await first
        assert (await client.post(CHAT, json=body)).status_code == 200


async def test_body_and_history_limits():
    app = create_app(limits=ServeLimits(max_body_bytes=256, max_messages=1))

    async def upload():
        yield b'{"input":"'
        yield b"x" * 250
        yield b'"}'

    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        assert (
            await client.post(CHAT, json={"messages": [MESSAGE] * 2})
        ).status_code == 413
        wrapped = {"role": "assistant", "output": [MESSAGE] * 2}
        assert (
            await client.post(CHAT, json={"messages": [wrapped]})
        ).status_code == 413
        assert (
            await client.post(RESPONSES, json={"input": "x" * 258})
        ).status_code == 413
        response = await client.post(
            RESPONSES, content=upload(), headers={"content-type": "application/json"}
        )
        assert response.status_code == 413


async def test_disconnect_during_silence_closes_producer_in_its_original_context():
    started = asyncio.Event()
    cleanup = asyncio.Event()
    resource: ContextVar[str | None] = ContextVar("resource", default=None)

    async def source():
        token = resource.set("leased")
        try:
            yield "first"
            started.set()
            await asyncio.Event().wait()
        finally:
            resource.reset(token)
            cleanup.set()

    async def receive():
        await started.wait()
        return {"type": "http.disconnect"}

    events = routes.with_keepalive(source(), None, "id")
    response = routes._EventStream(events, time.monotonic() + 3)
    await asyncio.wait_for(response({}, receive, AsyncMock()), 1)
    assert cleanup.is_set()


async def test_resource_gate_limits_and_metrics(monkeypatch):
    busy = peak = 0
    snapshots = []

    async def generate(**kwargs):
        nonlocal busy, peak
        async with resource_slot("llm"):
            busy += 1
            peak = max(peak, busy)
            first_token(text=False)
            await asyncio.sleep(0.01)
            first_token(text=True)
            snapshots.append(current_request.get())
            busy -= 1
        return {"id": kwargs["request_id"]}

    monkeypatch.setattr(routes, "generate_response", generate)
    app = create_app(limits=ServeLimits(max_llm=1))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://local"
    ) as client:
        responses = await asyncio.gather(
            *(client.post(CHAT, json={"messages": [MESSAGE]}) for _ in range(3))
        )
    assert len({r.json()["id"] for r in responses}) == 3
    assert peak == 1
    assert len({id(s) for s in snapshots}) == 3
    for request in snapshots:
        assert request.values["first_text_ms"] > request.values["first_token_ms"]
        assert request.values["llm_wait_ms"] >= 0


def test_warmup_and_shutdown(monkeypatch):
    monkeypatch.setenv("ESDC_SERVE_WARM_EMBEDDINGS", "1")
    with (
        patch("esdc.embedders.InternalEmbedder.generate_embedding") as warm,
        patch(
            "esdc.server.runtime.ServerRuntime.aclose", new_callable=AsyncMock
        ) as close,
    ):
        with TestClient(create_app()):
            warm.assert_called_once()
            close.assert_not_called()
        close.assert_awaited_once()


def test_cli_respects_log_level_and_nested_config(tmp_path, monkeypatch):
    from esdc.configs import Config
    from esdc.server.app import run_server

    monkeypatch.setenv("ESDC_CONFIG_DIR", str(tmp_path))
    monkeypatch.setenv("ESDC_LOG_LEVEL", "debug")
    for name in (
        "esdc",
        "esdc.server",
        "esdc.chat",
        "esdc.providers",
        "esdc.server.agent",
        "esdc.chat.agent",
        "esdc.chat.tools",
        "httpcore",
        "markdown_it",
        "urllib3",
    ):
        component = logging.getLogger(name)
        monkeypatch.setattr(component, "handlers", [])
        monkeypatch.setattr(component, "level", component.level)
        monkeypatch.setattr(component, "propagate", component.propagate)
    config = {
        "logging": {
            "server": {"file": {"path": "nested.log"}, "console": {"enabled": False}}
        }
    }
    logger = logging.getLogger("esdc.server")

    def serve(app, **kwargs):
        assert kwargs["log_level"] == "warning"
        assert logger.level == logging.WARNING
        assert logger.propagate is False
        logger.info("ignored")
        logger.warning("one record")
        logging.getLogger("esdc.search.semantic_resolver").warning("search record")

    with (
        patch.object(Config, "_load_config", return_value=config),
        patch("uvicorn.run", side_effect=serve),
    ):
        run_server(log_level="warning")
    for handler in logger.handlers:
        handler.close()
    text = (tmp_path / "nested.log").read_text()
    assert text.count("one record") == 1 and "ignored" not in text
    assert text.count("search record") == 1
    assert not (tmp_path / "logs/esdc.log").exists()
