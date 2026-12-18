"""OpenAI-compatible routes and the transport lifecycle shared by both APIs."""

import asyncio
import json
import logging
import time
from collections.abc import AsyncGenerator, Coroutine
from contextlib import aclosing
from typing import Any

import anyio
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import StreamingResponse
from starlette.types import Receive, Scope, Send

from esdc.metrics import observe
from esdc.server.agent_wrapper import generate_response, generate_streaming_response
from esdc.server.constants import SSE_KEEPALIVE_INTERVAL, SSE_STREAM_TIMEOUT
from esdc.server.limits import SEND_GRACE_SECONDS
from esdc.server.models import ChatCompletionRequest, ModelInfo, ModelList
from esdc.server.responses_events import (
    MAX_SSE_EVENT_BYTES,
    create_response_failed_event,
    create_response_incomplete_event,
    format_sse_event,
)
from esdc.server.responses_models import ResponsesRequest
from esdc.server.responses_wrapper import (
    generate_responses_stream,
    generate_responses_sync,
)

router = APIRouter()
logger = logging.getLogger("esdc.server.routes")


async def with_keepalive(
    stream: AsyncGenerator[str, None],
    request_obj: Request | None,
    request_id: str,
    *,
    deadline: float | None = None,
) -> AsyncGenerator[str, None]:
    """Keep a single producer alive across pings and apply backpressure.

    All generator steps, including cleanup, run in the same task so provider
    leases and tracing ContextVars survive yields. The ASGI response listens
    for disconnects directly; standalone consumers can pass a request here.
    """
    if deadline is None:
        deadline = time.monotonic() + SSE_STREAM_TIMEOUT
    queue: asyncio.Queue[str | Exception | None] = asyncio.Queue(maxsize=1)
    closing = False

    async def produce() -> None:
        try:
            async with aclosing(stream):
                async for chunk in stream:
                    if closing:
                        return
                    await queue.put(chunk)
        except asyncio.CancelledError:
            if not closing:
                await queue.put(RuntimeError("Upstream cancelled"))
            raise
        except Exception as exc:
            if not closing:
                await queue.put(exc)
        else:
            if not closing:
                await queue.put(None)

    producer = asyncio.create_task(produce())
    try:
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise asyncio.TimeoutError
            result = None
            with anyio.move_on_after(min(SSE_KEEPALIVE_INTERVAL, remaining)) as wait:
                result = await queue.get()
            if request_obj is not None and await request_obj.is_disconnected():
                observe("disconnects")
                logger.debug("[REQUEST %s] Client disconnected", request_id)
                return
            if wait.cancel_called:
                if time.monotonic() >= deadline:
                    raise asyncio.TimeoutError
                yield ": keep-alive\n\n"
            elif result is None:
                return
            elif isinstance(result, Exception):
                raise result
            else:
                yield result
    finally:
        closing = True
        producer.cancel()
        await asyncio.gather(producer, return_exceptions=True)


async def _until_disconnect(
    work: Coroutine[Any, Any, Any], receive: Receive, deadline: float
) -> Any:
    """Cancel pending work on disconnect even when the provider stays silent."""

    async def disconnected() -> None:
        while (await receive())["type"] != "http.disconnect":
            pass

    task = asyncio.create_task(work)
    watcher = asyncio.create_task(disconnected())
    try:
        done, _ = await asyncio.wait(
            {task, watcher},
            timeout=max(0, deadline - time.monotonic()),
            return_when=asyncio.FIRST_COMPLETED,
        )
        if task in done:
            return task.result()
        if watcher in done:
            watcher.result()
            observe("disconnects")
            raise HTTPException(499, "Client disconnected")
        raise asyncio.TimeoutError
    finally:
        for pending in (watcher, task):
            if not pending.done():
                pending.cancel()
        await asyncio.gather(task, watcher, return_exceptions=True)


class _EventStream(StreamingResponse):
    """Use one disconnect listener on every ASGI version, including 2.4+."""

    def __init__(self, events: AsyncGenerator[str, None], deadline: float) -> None:
        super().__init__(events, media_type="text/event-stream")
        self.events = events
        self.deadline = deadline

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        async def transmit() -> None:
            async with aclosing(self.events):
                await self.stream_response(send)

        try:
            # Allow the deadline event and [DONE] a brief window to drain.
            # A blocked socket cannot retain an admission slot indefinitely.
            await _until_disconnect(
                transmit(), receive, self.deadline + SEND_GRACE_SECONDS
            )
        except HTTPException as exc:
            if exc.status_code != 499:
                raise
        except asyncio.TimeoutError:
            observe("send_timeouts")
        except OSError:
            observe("disconnects")


class _PartialOutput:
    """Retain bounded frame references; decode only if a stream is interrupted."""

    def __init__(self) -> None:
        self.finished: list[str] = []
        self.pending: list[str] = []
        self.finished_size = 0
        self.pending_size = 0
        self.terminal = False

    def record(self, frame: str) -> None:
        if frame.startswith("event: response.output_item.done\n"):
            self.pending.clear()
            self.pending_size = 0
            if self.finished_size + len(frame) <= MAX_SSE_EVENT_BYTES:
                self.finished.append(frame)
                self.finished_size += len(frame)
        elif frame.startswith(
            (
                "event: response.output_text.delta\n",
                "event: response.reasoning_summary_text.delta\n",
            )
        ):
            # Keep a prefix of the open item. Never synthesize partial tool calls.
            self.pending_size += len(frame)
            if self.pending_size <= MAX_SSE_EVENT_BYTES:
                self.pending.append(frame)
        elif frame.startswith(
            (
                "event: response.completed\n",
                "event: response.incomplete\n",
                "event: response.failed\n",
            )
        ):
            self.terminal = True

    def items(self) -> list[dict[str, Any]]:
        def decode(frame: str) -> dict[str, Any]:
            return json.loads(frame.partition("\ndata: ")[2])

        items = [decode(frame)["item"] for frame in self.finished]
        if self.pending:
            first = decode(self.pending[0])
            text = "".join(decode(frame)["delta"] for frame in self.pending)
            item = {"id": first["item_id"], "status": "incomplete"}
            if first["type"] == "response.output_text.delta":
                item.update(
                    type="message",
                    role="assistant",
                    content=[{"type": "output_text", "text": text, "annotations": []}],
                )
            else:
                item.update(
                    type="reasoning",
                    summary=[{"type": "reasoning_summary_text", "text": text}],
                )
            items.append(item)
        return items


async def _events(
    source: AsyncGenerator[str, None],
    request: Request,
    model: str,
    *,
    chat: bool,
) -> AsyncGenerator[str, None]:
    """Apply framing exactly once and produce protocol-specific terminal errors."""
    request_id = request.state.request_id
    seq = 1
    partial = _PartialOutput()
    try:
        async with aclosing(
            with_keepalive(source, None, request_id, deadline=request.state.deadline)
        ) as events:
            async for chunk in events:
                if chunk.startswith(":"):
                    yield chunk
                elif chunk.strip() in ("[DONE]", "data: [DONE]"):
                    break
                else:
                    if not chat:
                        partial.record(chunk)
                        if chunk.startswith("event: response.created\n"):
                            observe(
                                "response_created_ms",
                                (time.monotonic() - request.state.started) * 1000,
                            )
                    yield f"data: {chunk}\n\n" if chat else chunk
                    seq += 1
    except Exception as exc:
        timeout = isinstance(exc, asyncio.TimeoutError)
        code = "timeout" if timeout else "server_error"
        message = "Request timed out" if timeout else "Response generation failed"
        observe(code)
        logger.warning("[REQUEST %s] %s: %s", request_id, code, type(exc).__name__)
        if chat:
            delta = (
                {"role": "assistant", "content": f"Error: {message}"}
                if seq == 1
                else {"content": ""}
            )
            data = {
                "id": request_id,
                "object": "chat.completion.chunk",
                "created": int(time.time()),
                "model": model,
                "choices": [{"index": 0, "delta": delta, "finish_reason": "stop"}],
                "error": {"type": code, "message": message},
            }
            yield f"data: {json.dumps(data)}\n\n"
        elif partial.terminal:
            # The deadline may fall between a terminal event and generator EOF.
            pass
        elif output := partial.items():
            yield format_sse_event(
                create_response_incomplete_event(
                    seq, request_id, model, output, {"type": code, "message": message}
                )
            )
        else:
            yield format_sse_event(
                create_response_failed_event(
                    seq, request_id, model, {"type": code, "message": message}
                )
            )
    yield "data: [DONE]\n\n"


async def _generate(
    request: ChatCompletionRequest | ResponsesRequest, http: Request
) -> Any:
    limits = http.app.state.limits
    chat = isinstance(request, ChatCompletionRequest)
    options: dict[str, Any] = {
        "request_id": http.state.request_id,
        "model": request.model,
        "temperature": request.temperature,
        "reasoning_effort": request.reasoning_effort,
    }
    if isinstance(request, ChatCompletionRequest):
        # OpenWebUI can wrap a full list of Responses items in one Chat turn.
        count = sum(
            len(msg.output) if msg.role == "assistant" and msg.output else 1
            for msg in request.messages
        )
        options["messages"] = request.messages
        cap = request.max_completion_tokens or request.max_tokens
        if cap and request.max_tokens:
            cap = min(cap, request.max_tokens)
    else:
        count = 1 if isinstance(request.input, str) else len(request.input)
        options.update(
            input_messages=request.input,
            instructions=request.instructions,
            tools=request.tools,
        )
        cap = request.max_output_tokens
    if count > limits.max_messages:
        raise HTTPException(413, "Too many input messages")
    if len(request.model.encode("utf-8")) > 1024:
        raise HTTPException(422, "Model identifier too long")
    options["max_output_tokens"] = min(
        cap or limits.max_output_tokens, limits.max_output_tokens
    )
    streaming = request.stream
    # SDK responses.create() asks for JSON without specifying stream.
    # Preserve the historical SSE default for clients accepting anything.
    if (
        not chat
        and "stream" not in request.model_fields_set
        and http.headers.get("accept", "").strip().lower() == "application/json"
    ):
        streaming = False
    observe("messages", count)
    observe("stream", int(streaming))
    deadline = http.state.deadline
    if time.monotonic() >= deadline:
        raise HTTPException(504, "Request timed out")
    if streaming:
        http.state.stream = True
        stream = generate_streaming_response if chat else generate_responses_stream
        return _EventStream(
            _events(stream(**options), http, request.model, chat=chat), deadline
        )

    generate = generate_response if chat else generate_responses_sync
    try:
        return await _until_disconnect(generate(**options), http.receive, deadline)
    except asyncio.TimeoutError as exc:
        observe("timeout")
        raise HTTPException(504, "Request timed out") from exc
    except HTTPException:
        raise
    except Exception as exc:
        logger.error("[REQUEST %s] %s", http.state.request_id, type(exc).__name__)
        raise HTTPException(500, "Response generation failed") from exc


@router.get("/models")
async def list_models() -> ModelList:
    model = ModelInfo(id="iris", created=int(time.time()), owned_by="IRIS")
    return ModelList(data=[model])


@router.post("/chat/completions", response_model=None)
async def chat_completions(request: ChatCompletionRequest, request_obj: Request):
    """Create an OpenAI-compatible chat completion."""
    return await _generate(request, request_obj)


@router.post("/responses", response_model=None)
async def create_response(request: ResponsesRequest, request_obj: Request):
    """Create a stateless Open Responses response."""
    return await _generate(request, request_obj)
