"""Shared event streamer for LangGraph agent callbacks and node updates.

Token streams use astream_events(version="v2"). Non-streaming API calls can
read completed node updates without enabling provider token callbacks.

While evidence is pending, publish only the node's checked update.
For ordinary token streams, thinking tags
pass through as-is in content tokens — the consuming frontend
(e.g. OpenWebUI) handles detection and rendering.
If a model emits a `reasoning_content` field on AIMessageChunk,
it is yielded as a separate `reasoning_token` event.

Handles GraphRecursionError by yielding a `recursion_error` event
so consumers can emit a user-friendly response instead of a raw error.
"""

from __future__ import annotations

import logging
import re
import time
from collections.abc import AsyncGenerator, Iterator
from typing import Any, cast

from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.runnables import RunnableConfig

from esdc.chat.tool_names import ToolNameMap
from esdc.chat.tool_output import tool_result
from esdc.chat.tool_registry import canonical_tool_name

logger = logging.getLogger("esdc.chat.event_streamer")

# Startup nodes, up to 50 agent/tools pairs, and a final synthesis.
DEFAULT_RECURSION_LIMIT = 110


def _coerce_content_to_str(content: Any) -> str:
    """Normalize LLM chunk/message content to plain text.

    Providers like Anthropic emit lists of content blocks
    ([{"type": "text", "text": ...}, ...]) instead of a plain string.
    Downstream consumers concatenate content with `+=`, so anything
    non-string must be flattened here.
    """
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and block.get("type", "text") == "text":
                parts.append(block.get("text") or "")
        return "".join(parts)
    return str(content)


def _reasoning_content(message: Any) -> str:
    """Read provider reasoning from a chunk or a completed response."""
    extra = getattr(message, "additional_kwargs", None) or {}
    return _coerce_content_to_str(
        extra.get("reasoning_content") or getattr(message, "reasoning_content", None)
    )


def _client_result(message: ToolMessage) -> str:
    """Return the client view when the agent capped the model's observation."""
    if isinstance(message.artifact, dict):
        result = message.artifact.get("client_result")
        if isinstance(result, str):
            return result
    return _coerce_content_to_str(message.content)


class _StreamState:
    """Per-invocation state shared by the streamed chunks and node updates."""

    def __init__(self) -> None:
        self.pending: dict[str, str] = {}
        self.images: list[str] = []
        self.streamed_text = False
        self.streamed_reasoning = False
        self.completed = False

    def complete(
        self, message: AIMessage, model_output: AIMessage | None = None
    ) -> Iterator[dict[str, Any]]:
        """Publish the node's normalized calls, keeping provider usage metadata."""
        self.pending = {
            call_id: call["name"]
            for call in message.tool_calls
            if (call_id := call.get("id"))
        }
        content = _coerce_content_to_str(message.content)
        suffix = ""
        if not message.tool_calls:
            missing = [image for image in self.images if image not in content]
            if missing:
                suffix = "\n\n" + "\n\n".join(missing)
                content += suffix

        # Some providers only return a complete message. Token-only consumers
        # also need to see those replies and any newly appended images.
        if not self.streamed_reasoning and (reasoning := _reasoning_content(message)):
            yield {"type": "reasoning_token", "content": reasoning}
        if delta := (suffix if self.streamed_text else content):
            yield {"type": "token", "content": delta}
        self.streamed_text = self.streamed_reasoning = False

        # A guardrail may have replaced the model response with a new AIMessage.
        # Keep the replacement's content and tool_calls, even when they're empty.
        updates: dict[str, Any] = {"content": content}
        if model_output is not None:
            if not message.usage_metadata and model_output.usage_metadata:
                updates["usage_metadata"] = model_output.usage_metadata
            if not message.response_metadata and model_output.response_metadata:
                updates["response_metadata"] = model_output.response_metadata
        self.completed = True
        yield {
            "type": "message_complete",
            "ai_message": message.model_copy(update=updates),
        }

    def tool_result(
        self, call_id: str, name: str, result: str, status: str
    ) -> dict[str, Any]:
        if canonical_tool_name(name) == "esdc_code_interpreter" and status == "success":
            for image in re.findall(r"!\[Generated Plot\]\(https?://[^)]+\)", result):
                if image not in self.images:
                    self.images.append(image)
        return {
            "type": "tool_result",
            "tool_name": name,
            "tool_call_id": call_id,
            "result": result,
            "status": status,
        }

    def message_result(self, name: str, message: ToolMessage) -> dict[str, Any]:
        event = self.tool_result(
            message.tool_call_id, name, _client_result(message), message.status
        )
        model = message.response_metadata
        client = message.artifact if isinstance(message.artifact, dict) else {}
        if "client_result" in client and ("sources" in client or "sources" in model):
            event["model_result"] = _coerce_content_to_str(message.content)
        for key in ("evidence_status", "truncated", "complete", "cursor", "warnings"):
            if key in client or key in model:
                event[key] = client.get(key, model.get(key))
        if message.status == "success" and not model.get("inconclusive"):
            sources = model.get("sources", [])
            if "sources" in client or sources:
                event["sources"] = client.get("sources", sources)
                if event["sources"]:
                    event["source"] = event["sources"][0]
                if sources != event["sources"]:
                    event["model_sources"] = sources
        return event

    def tool_events(self, output: dict[str, Any]) -> Iterator[dict[str, Any]]:
        """Each node result, including a rejection, consumes exactly its own ID."""
        for message in output.get("messages", []):
            if not isinstance(message, ToolMessage):
                continue
            call_id = message.tool_call_id
            name = self.pending.pop(call_id, None)
            if name is None:
                logger.warning(
                    "[STREAM] Unmatched or duplicate tool result: %s", call_id
                )
                continue
            yield self.message_result(name, message)

        # Accepted external calls are the only calls the node leaves unanswered.
        # A rejected external call already has an error ToolMessage above.
        if output.get("external_handoff"):
            for call_id, name in self.pending.items():
                yield {
                    "type": "external_tool_call",
                    "tool_name": name,
                    "tool_call_id": call_id,
                    "marker_tool_name": name,
                }
        self.pending.clear()

    def node_events(
        self, name: str, output: Any, model_output: AIMessage | None = None
    ) -> Iterator[dict[str, Any]]:
        """Interpret only the node's new messages, never the accumulated history."""
        if not isinstance(output, dict):
            return
        if name in ("manage_context", "agent"):
            metadata = output.get("context_metadata")
            if metadata is not None:
                yield {"type": "context_metadata", "metadata": metadata}
        if name == "agent":
            messages = output.get("messages", [])
            if messages and isinstance(messages[-1], AIMessage):
                yield from self.complete(messages[-1], model_output)
        elif name == "tools":
            yield from self.tool_events(output)

    def callback_result(self, name: str, output: Any) -> dict[str, Any]:
        """Support standalone callbacks without guessing between same-name calls."""
        if isinstance(output, ToolMessage):
            call_id = output.tool_call_id
            name = self.pending.pop(call_id, output.name or name)
            return self.message_result(name, output)
        matches = [
            call_id
            for call_id, tool_name in self.pending.items()
            if canonical_tool_name(tool_name) == canonical_tool_name(name)
        ]
        if len(matches) == 1:
            call_id = matches[0]
            del self.pending[call_id]
        else:
            logger.warning("[STREAM] No unique tool_call_id for callback: %s", name)
            call_id = ""
        message = tool_result(name, call_id, "" if output is None else output)
        return self.message_result(name, message)


async def astream_agent_events(
    agent,
    messages: list,
    config: RunnableConfig | None = None,
    *,
    updates_only: bool = False,
) -> AsyncGenerator[dict[str, Any], None]:
    """Stream normalized events, optionally emitting text only at node completion.

    Yields normalized event dicts:
      {"type": "token", "content": "..."}
          Individual LLM token from on_chat_model_stream.
          Guarded calls emit text only after the node checks the response.

      {"type": "reasoning_token", "content": "..."}
          Token from AIMessageChunk.reasoning_content, if present.
          Models that don't emit this field simply won't yield these events.

      {"type": "message_complete", "ai_message": AIMessage}
          Agent node's AIMessage, including all normalized tool calls and usage.

      {"type": "tool_result", "tool_name": "...",
       "result": "...", "tool_call_id": "...", "status": "success" | "error"}
          A ToolMessage from the tools node, matched by its tool_call_id.

      {"type": "external_tool_call", "tool_name": "...",
       "tool_call_id": "...", "marker_tool_name": "..."}
          Client handoff for a call already published in message_complete.

      {"type": "context_metadata", "metadata": {...}}
          Context metadata from manage_context and each agent update.

      {"type": "recursion_error", "message": "..."}
          Emitted when LangGraph's recursion limit is exceeded.
          Consumers should stop and return a user-friendly error.
    """
    if config is None:
        config = RunnableConfig(
            configurable={"thread_id": f"stream_{time.time_ns()}"},
            recursion_limit=DEFAULT_RECURSION_LIMIT,
        )
    elif "recursion_limit" not in config:
        config = {**config, "recursion_limit": DEFAULT_RECURSION_LIMIT}

    stream_start = time.perf_counter()
    first_token_time: float | None = None
    event_count = 0
    token_count = 0
    state = _StreamState()
    wire = getattr(agent, "_esdc_tool_name_map", None)
    model_output: AIMessage | None = None
    graph_mode = updates_only
    awaiting_evidence = False
    source = None

    try:
        if updates_only:
            source = agent.astream(
                {"messages": messages}, config=config, stream_mode="updates"
            )
        else:
            source = agent.astream_events(
                {"messages": messages}, config=config, version="v2"
            )
        async for event in source:
            event_count += 1
            if updates_only:
                for name, output in event.items():
                    for item in state.node_events(name, output):
                        yield item
                continue

            event_type = event.get("event")
            data = event.get("data", {})
            name = event.get("name", "")

            if event_type in ("on_chat_model_stream", "on_llm_stream"):
                # LangGraph propagates callbacks even with callbacks=[] on the
                # model. Never send provisional text or reasoning to a client.
                if awaiting_evidence:
                    continue
                chunk = data.get("chunk")
                if not chunk:
                    continue

                content = _coerce_content_to_str(getattr(chunk, "content", chunk))
                if content:
                    if first_token_time is None:
                        first_token_time = time.perf_counter()
                        ttft_ms = (first_token_time - stream_start) * 1000
                        logger.debug("[STREAM_START] ttft=%.2fms", ttft_ms)

                    token_count += 1
                    state.streamed_text = True
                    yield {"type": "token", "content": content}

                if reasoning_content := _reasoning_content(chunk):
                    token_count += 1
                    state.streamed_reasoning = True
                    yield {"type": "reasoning_token", "content": reasoning_content}

            elif event_type == "on_chain_start" and name == "agent":
                graph_mode = True
                model_output = None
                inputs = data.get("input")
                if isinstance(inputs, dict) and "missing_evidence" in inputs:
                    awaiting_evidence = bool(inputs["missing_evidence"])

            elif event_type == "on_chat_model_end":
                # Provider callbacks precede the node's ID normalization.
                output = data.get("output")
                if isinstance(output, AIMessage):
                    if not graph_mode and isinstance(wire, ToolNameMap):
                        output = cast(AIMessage, wire.message_from_wire(output))
                    model_output = output

            elif event_type == "on_tool_end" and not graph_mode:
                # Compatibility for callers with model/tool callbacks only.
                if model_output is not None:
                    for item in state.complete(model_output):
                        yield item
                    model_output = None
                if isinstance(wire, ToolNameMap):
                    name = wire.to_display(name)
                yield state.callback_result(name, data.get("output"))

            elif event_type == "on_chain_end":
                # Only direct graph nodes publish updates. A caller can name
                # the graph itself "agent", and its output repeats the history.
                parents = event.get("parent_ids")
                if parents is not None and len(parents) != 1:
                    continue
                output = data.get("output")
                if not isinstance(output, dict):
                    continue
                if name in ("init", "tools") and "missing_evidence" in output:
                    awaiting_evidence = bool(output["missing_evidence"])
                for item in state.node_events(name, output, model_output):
                    yield item
                if name in ("agent", "tools"):
                    graph_mode = True
                if name == "agent":
                    model_output = None

    except Exception as e:
        from langgraph.errors import GraphRecursionError

        if isinstance(e, GraphRecursionError):
            recursion_limit = config.get("recursion_limit", "unknown")  # type: ignore[arg-type]
            logger.error(
                "[STREAM] GraphRecursionError | limit=%s | events=%d | tokens=%d",
                recursion_limit,
                event_count,
                token_count,
            )
            yield {
                "type": "recursion_error",
                "message": (
                    "Maaf, permintaan Anda memerlukan terlalu banyak"
                    " langkah pemrosesan. Silakan sederhanakan"
                    " pertanyaan atau coba lagi."
                ),
            }
            return

        raise
    finally:
        # Release the graph producer on early return, failure or cancellation.
        if close := getattr(source, "aclose", None):
            await close()

    if not graph_mode and model_output is not None:
        for item in state.complete(model_output):
            yield item

    if not state.completed and token_count == 0:
        logger.warning("[STREAM] No LLM tokens streamed, yielding fallback")
        fallback = AIMessage(
            content="Maaf, saya tidak dapat memproses permintaan "
            "Anda. Silakan coba lagi."
        )
        yield {"type": "message_complete", "ai_message": fallback}

    total_ms = (time.perf_counter() - stream_start) * 1000
    logger.debug(
        "[STREAM_END] total=%.2fms events=%d tokens=%d",
        total_ms,
        event_count,
        token_count,
    )
