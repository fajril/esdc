"""Admission, request deadlines and accounting for both generation endpoints."""

import asyncio
import logging
import os
import time
import uuid
from dataclasses import dataclass, fields

import anyio
from fastapi import HTTPException
from starlette.datastructures import Headers, MutableHeaders
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from esdc.metrics import RequestMetrics, current_request, observe
from esdc.server.constants import SSE_STREAM_TIMEOUT

logger = logging.getLogger("esdc.server.requests")
SEND_GRACE_SECONDS = 1


@dataclass(frozen=True)
class ServeLimits:
    max_requests: int = 16
    max_queue: int = 16
    queue_timeout: float = 5
    timeout: float = SSE_STREAM_TIMEOUT
    max_body_bytes: int = 8 * 1024 * 1024
    max_messages: int = 1024
    max_output_tokens: int = 8192
    max_llm: int = 4
    max_tools: int = 8

    @classmethod
    def from_env(cls) -> "ServeLimits":
        values = {}
        for field in fields(cls):
            env = f"ESDC_SERVE_{field.name.upper()}"
            value = int(os.getenv(env, str(field.default)))
            minimum = 0 if field.name == "max_queue" else 1
            if value < minimum:
                raise ValueError(f"{env} must be at least {minimum}")
            values[field.name] = value
        return cls(**values)


class GenerationMiddleware:
    """Own a slot through the final ASGI send, including SSE and cleanup."""

    def __init__(self, app: ASGIApp, limits: ServeLimits) -> None:
        self.app = app
        self.limits = limits
        self.available = asyncio.Semaphore(limits.max_requests)
        self.slots = {
            "llm": asyncio.Semaphore(limits.max_llm),
            "tool": asyncio.Semaphore(limits.max_tools),
        }
        self.admitted = 0
        self.active = 0

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope["path"] if scope["type"] == "http" else ""
        root = scope.get("root_path", "")
        if root and path.startswith(root + "/"):
            path = path[len(root) :]
        if scope.get("method") != "POST" or path not in {
            "/v1/chat/completions",
            "/v1/responses",
        }:
            await self.app(scope, receive, send)
            return

        limits = self.limits
        started = time.monotonic()
        deadline = started + limits.timeout
        length = Headers(scope=scope).get("content-length")
        if length is not None and (not length.isascii() or not length.isdigit()):
            await JSONResponse({"detail": "Invalid Content-Length"}, 400)(
                scope, receive, send
            )
            return
        if length and (len(length) > 20 or int(length) > limits.max_body_bytes):
            await JSONResponse({"detail": "Request too large"}, 413)(
                scope, receive, send
            )
            return

        async def busy() -> None:
            await JSONResponse(
                {"detail": "Server busy"}, 503, headers={"Retry-After": "1"}
            )(scope, receive, send)

        if self.admitted >= limits.max_requests + limits.max_queue:
            await busy()
            return

        self.admitted += 1
        try:
            try:
                if self.available.locked():
                    with anyio.fail_after(min(limits.queue_timeout, limits.timeout)):
                        await self.available.acquire()
                else:
                    await self.available.acquire()
            except TimeoutError:
                await busy()
                return
            try:
                self.active += 1
                await self._run(scope, receive, send, started, deadline)
            finally:
                self.active -= 1
                self.available.release()
        finally:
            self.admitted -= 1

    async def _run(
        self,
        scope: Scope,
        receive: Receive,
        send: Send,
        started: float,
        deadline: float,
    ) -> None:
        from esdc.server.runtime import active_runtime

        request_id = (
            f"resp_{uuid.uuid4().hex[:24]}"
            if scope["path"].endswith("/responses")
            else f"chatcmpl-{uuid.uuid4().hex[:12]}"
        )
        state = scope.setdefault("state", {})
        state.update(request_id=request_id, deadline=deadline, started=started)
        metrics = RequestMetrics(started, self.slots, request_id)
        token = current_request.set(metrics)
        rt = active_runtime.set(scope["app"].state.runtime)
        observe("queue_ms", (time.monotonic() - started) * 1000)
        observe("active_requests", self.active)
        observe("event_loop_lag_ms", scope["app"].state.event_loop_lag_ms)
        body_bytes = 0
        body_read = False
        status = 500

        async def read_limited() -> Message:
            nonlocal body_bytes, body_read
            if body_read:
                return await receive()
            try:
                message = await asyncio.wait_for(receive(), deadline - time.monotonic())
            except asyncio.TimeoutError as exc:
                raise HTTPException(408, "Request body timed out") from exc
            body_bytes += len(message.get("body", b""))
            if body_bytes > self.limits.max_body_bytes:
                raise HTTPException(413, "Request too large")
            body_read = not message.get("more_body", False)
            return message

        sent_first_body = False
        send_expired = False

        async def send_counted(message: Message) -> None:
            nonlocal status, sent_first_body, send_expired
            if send_expired:
                return
            if message["type"] == "http.response.start":
                status = message["status"]
                MutableHeaders(scope=message)["X-Request-ID"] = request_id
            if state.get("stream"):
                # _EventStream bounds the complete send loop, including cleanup.
                await send(message)
            else:
                remaining = deadline + SEND_GRACE_SECONDS - time.monotonic()
                with anyio.move_on_after(remaining) as wait:
                    await send(message)
                if wait.cancel_called:
                    send_expired = True
                    observe("send_timeouts")
                    return
            if body := message.get("body"):
                observe("output_bytes", len(body))
                if not sent_first_body:
                    observe("first_body_ms", (time.monotonic() - started) * 1000)
                    sent_first_body = True

        try:
            await self.app(scope, read_limited, send_counted)
        finally:
            active_runtime.reset(rt)
            current_request.reset(token)
            if logger.isEnabledFor(logging.INFO):
                with metrics.lock:
                    values = {k: round(v, 3) for k, v in metrics.values.items()}
                logger.info(
                    "[REQUEST %s] END path=%s status=%d duration_ms=%.2f metrics=%s",
                    request_id,
                    scope["path"],
                    status,
                    1000 * (time.monotonic() - started),
                    values,
                )
