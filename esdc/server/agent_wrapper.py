"""OpenAI Chat Completions adapter. Agent tools run entirely server-side."""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from typing import Any

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

from esdc.chat.agent import (
    create_agent,
    generate_conversation_tags,
    generate_conversation_title,
)
from esdc.chat.event_streamer import astream_agent_events
from esdc.chat.tool_registry import provider_tool_name
from esdc.configs import Config as Config
from esdc.metrics import current_request, observe
from esdc.providers import create_llm_from_config
from esdc.server.cache import parse_tool_arguments
from esdc.server.execution import Execution, NoProviderConfigured, prepare_execution
from esdc.server.message_utils import append_response_items, get_field
from esdc.server.stream_utils import SSE_LINE_BYTE_LIMIT, encode_json

logger = logging.getLogger("esdc.server.agent")


def convert_messages_to_langchain(messages: list[Any]) -> list[Any]:
    """Convert dicts and Pydantic messages, including OpenWebUI history."""
    converted: list[Any] = []
    for msg in messages:
        role = get_field(msg, "role")
        content = get_field(msg, "content") or ""
        if role in ("system", "developer"):
            converted.append(SystemMessage(content=content))
        elif role == "user":
            converted.append(HumanMessage(content=content))
        elif role == "tool":
            converted.append(
                ToolMessage(
                    content=content, tool_call_id=get_field(msg, "tool_call_id") or ""
                )
            )
        elif role == "assistant":
            output = get_field(msg, "output")
            if isinstance(output, list) and output:
                append_response_items(converted, output, default_role="assistant")
                continue
            tool_calls = get_field(msg, "tool_calls")
            converted.append(
                _make_ai_message(
                    content,
                    get_field(msg, "reasoning_content"),
                    _convert_native_tool_calls(tool_calls)
                    if isinstance(tool_calls, list)
                    else None,
                )
            )
    return converted


def _make_ai_message(
    content: str = "",
    reasoning_content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
) -> AIMessage:
    extra = {"reasoning_content": reasoning_content} if reasoning_content else {}
    return AIMessage(
        content=content, additional_kwargs=extra, tool_calls=tool_calls or []
    )


def _convert_native_tool_calls(tool_calls: list[Any]) -> list[dict[str, Any]]:
    converted = []
    for call in tool_calls:
        function = get_field(call, "function")
        converted.append(
            {
                "name": provider_tool_name(get_field(function, "name", "")),
                "args": parse_tool_arguments(get_field(function, "arguments", "{}")),
                "id": get_field(call, "id", ""),
            }
        )
    return converted


def _completion_id() -> str:
    return f"chatcmpl-{uuid.uuid4().hex[:12]}"


def create_openai_chunk(
    content: str = "",
    model: str = "iris",
    finish_reason: str | None = None,
    chunk_id: str | None = None,
) -> dict:
    """Create a Chat Completions chunk without the route's SSE framing."""
    return {
        "id": chunk_id or _completion_id(),
        "object": "chat.completion.chunk",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"content": content},
                "finish_reason": finish_reason,
            }
        ],
    }


def create_reasoning_chunk(
    content: str = "",
    model: str = "iris",
    finish_reason: str | None = None,
    chunk_id: str | None = None,
) -> dict:
    """Create a chunk containing only the provider's reasoning field."""
    chunk = create_openai_chunk("", model, finish_reason, chunk_id)
    chunk["choices"][0]["delta"] = {"reasoning_content": content}
    return chunk


def _chat_usage(run: Execution | None) -> dict[str, int] | None:
    if run is None or not run.usage:
        return None
    return {
        "prompt_tokens": run.usage["input_tokens"],
        "completion_tokens": run.usage["output_tokens"],
        "total_tokens": run.usage["total_tokens"],
    }


def _chat_execution(
    messages: list,
    temperature: float | None,
    reasoning_effort: str | None,
    max_output_tokens: int | None,
    request_id: str,
):
    return prepare_execution(
        messages,
        temperature=temperature,
        reasoning_effort=reasoning_effort,
        max_output_tokens=max_output_tokens,
        request_id=request_id,
        llm_factory=create_llm_from_config,
        agent_factory=create_agent,
        event_stream=astream_agent_events,
        title_generator=generate_conversation_title,
        tags_generator=generate_conversation_tags,
    )


async def _chat_deltas(
    run: Execution, messages: list, *, stream: bool
) -> AsyncIterator[tuple[str, str]]:
    """Use the same text, reasoning and paragraph boundaries in both modes."""
    if run.ancillary_json is not None:
        yield "content", run.ancillary_json
        return
    converted = convert_messages_to_langchain(messages)
    async for event in run.events(converted, stream=stream):
        kind = event["type"]
        if kind == "token":
            yield "content", event["content"]
        elif kind == "reasoning_token":
            yield "reasoning_content", event["content"]
        elif kind == "message_complete" and get_field(
            event["ai_message"], "tool_calls"
        ):
            yield "content", "\n\n"
        elif kind == "recursion_error":
            yield "content", event["message"]
            return


def _encode_chunks(
    envelope: dict,
    key: str,
    text: str,
    finish_reason: str | None = None,
    usage: dict[str, int] | None = None,
    *,
    first: bool = False,
) -> Iterator[str]:
    """Split only delta values, accounting for JSON escaping and SSE framing."""
    # Even a control character uses at most six UTF-8 bytes in JSON.
    size = 16_384
    for offset in range(0, max(1, len(text)), size):
        last = offset + size >= len(text)
        delta = {key: text[offset : offset + size]}
        if first and offset == 0:
            delta["role"] = "assistant"
        envelope["choices"][0].update(
            delta=delta,
            finish_reason=finish_reason if last else None,
        )
        if last and usage:
            envelope["usage"] = usage
        data = encode_json(envelope)
        if len(data) + len("data: \n\n") > SSE_LINE_BYTE_LIMIT:
            raise ValueError("Chat completion chunk exceeds SSE byte limit")
        yield data.decode()


def _error_text(exc: Exception, request_id: str) -> str:
    if isinstance(exc, asyncio.TimeoutError) and current_request.get() is not None:
        raise exc
    observe("generation_errors")
    if isinstance(exc, NoProviderConfigured):
        return f"Error: {str(exc).rstrip('.')}."
    logger.error("[%s] Chat generation failed: %s", request_id, type(exc).__name__)
    return "Error: Unable to generate a response."


async def generate_streaming_response(
    messages: list,
    model: str = "iris",
    temperature: float | None = None,
    request_id: str | None = None,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
) -> AsyncGenerator[str, None]:
    """Yield JSON chunks; the route adds the SSE data prefix and [DONE]."""
    request_id = request_id or _completion_id()
    envelope = create_openai_chunk(model=model[:1024], chunk_id=request_id[:256])
    run = None
    has_output = False
    try:
        async with _chat_execution(
            messages, temperature, reasoning_effort, max_output_tokens, request_id
        ) as run:
            async for key, text in _chat_deltas(run, messages, stream=True):
                for data in _encode_chunks(envelope, key, text, first=not has_output):
                    has_output = True
                    yield data
        final_text, reason = "", run.finish_reason
    except Exception as exc:
        error = _error_text(exc, request_id)
        envelope["error"] = {"type": "server_error", "message": error}
        # A diagnostic in delta.content would corrupt the model's partial text.
        final_text, reason = "" if has_output else error, "stop"
    for data in _encode_chunks(
        envelope, "content", final_text, reason, _chat_usage(run), first=not has_output
    ):
        yield data


async def generate_response(
    messages: list,
    model: str = "iris",
    temperature: float | None = None,
    use_native_format: bool = True,
    reasoning_effort: str | None = None,
    max_output_tokens: int | None = None,
    request_id: str | None = None,
) -> dict[str, Any]:
    """Collect Chat Completions output without serializing individual deltas."""
    request_id = request_id or _completion_id()
    result: dict[str, Any] = {
        "id": request_id,
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
    }
    message: dict[str, Any] = {"role": "assistant"}
    run = None
    parts: dict[str, list[str]] = {"content": [], "reasoning_content": []}
    try:
        async with _chat_execution(
            messages, temperature, reasoning_effort, max_output_tokens, request_id
        ) as run:
            async for key, text in _chat_deltas(run, messages, stream=False):
                parts[key].append(text)
        reason = run.finish_reason
    except Exception as exc:
        error = _error_text(exc, request_id)
        result["error"] = {"type": "server_error", "message": error}
        if not any(parts.values()):
            parts["content"].append(error)
        reason = "stop"
    message["content"] = "".join(parts["content"]) or None
    if parts["reasoning_content"]:
        message["reasoning_content"] = "".join(parts["reasoning_content"])
    if usage := _chat_usage(run):
        result["usage"] = usage
    result["choices"] = [{"index": 0, "message": message, "finish_reason": reason}]
    return result
