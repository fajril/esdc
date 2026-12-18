"""SSE event payload builders for streaming responses."""

import copy
import time
from typing import Any

from esdc.server.stream_utils import MAX_DELTA_BYTES, SSE_LINE_BYTE_LIMIT, encode_json

# Budget for terminal output, before checking the complete event on the wire.
MAX_SSE_EVENT_BYTES = MAX_DELTA_BYTES
# The model receives a separate, smaller observation. This copy is for
# display and citations in function_call_output items.
MAX_TOOL_RESULT_TEXT_CHARS = 40_000
TRUNCATION_SUFFIX = "... [truncated]"
# Stub length used when slimming oversized terminal events.
_SLIM_TEXT_CHARS = 500


def _truncate(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + TRUNCATION_SUFFIX


def create_function_call_output_item(
    item_id: str,
    call_id: str,
    text: str,
    max_text_chars: int = MAX_TOOL_RESULT_TEXT_CHARS,
) -> dict[str, Any]:
    """Build a function_call_output item with size-capped result text.

    Uncapped tool results (document search dumps, query output) can push a
    single SSE event past SSE_LINE_BYTE_LIMIT and break streaming clients.
    """
    return {
        "id": item_id,
        "type": "function_call_output",
        "status": "completed",
        "call_id": call_id,
        "output": [{"type": "input_text", "text": _truncate(text, max_text_chars)}],
    }


def _fits(output: list[dict[str, Any]], max_bytes: int) -> bool:
    # Count brackets and commas; stop before serializing a whole tool history.
    size = 2 + max(0, len(output) - 1)
    for item in output:
        size += len(encode_json(item))
        if size > max_bytes:
            return False
    return size <= max_bytes


def _omit_arguments(item: dict[str, Any]) -> None:
    # A JSON prefix is neither executable nor safe to treat as an empty call.
    # The complete string is available in function_call_arguments.delta.
    item["arguments"] = ""
    item["arguments_omitted"] = True


def _shorten_parts(item: dict[str, Any], field: str) -> None:
    parts = item.get(field, [])
    if field == "output" and item.get("sources"):
        # The full item was already delivered. A sliced JSON string would
        # leave an invalid document page with a cursor for unseen text.
        item["output"] = []
        item["output_omitted"] = True
        item.pop("cursor", None)
        return
    if isinstance(parts, str):
        item[field] = _truncate(parts, _SLIM_TEXT_CHARS)
    elif isinstance(parts, list):
        for part in parts:
            if isinstance(part, dict) and isinstance(part.get("text"), str):
                part["text"] = _truncate(part["text"], _SLIM_TEXT_CHARS)


def slim_output_items(
    output: list[dict[str, Any]],
    max_bytes: int = MAX_SSE_EVENT_BYTES,
) -> list[dict[str, Any]]:
    """Bound the repeated output snapshot, preserving IDs and the final answer.

    The client already has the deltas and item events. Prefer shortening display
    copies of tool results and reasoning before omitting large argument strings
    or shortening message text. Never mutate the originals or renumber items.
    """
    if _fits(output, max_bytes):
        return output

    slimmed = copy.deepcopy(output)
    for field in ("output", "summary"):
        matching = [item for item in slimmed if field in item]
        for item in matching:
            _shorten_parts(item, field)
        if matching and _fits(slimmed, max_bytes):
            return slimmed

    calls = [
        item for item in slimmed if len(item.get("arguments") or "") > _SLIM_TEXT_CHARS
    ]
    for item in calls:
        _omit_arguments(item)
    if calls and _fits(slimmed, max_bytes):
        return slimmed

    messages = [i for i, item in enumerate(slimmed) if item.get("type") == "message"]
    for index in messages[:-1]:
        _shorten_parts(slimmed[index], "content")
    if len(messages) > 1 and _fits(slimmed, max_bytes):
        return slimmed

    # Even the previews can overflow on a long run. Prefer the full final
    # message and references to previously delivered items over previews.
    references = [
        {k: v for k, v in item.items() if k in ("id", "type", "status", "call_id")}
        for item in slimmed
    ]
    if messages:
        last = messages[-1]
        reference = references[last]
        references[last] = slimmed[last]
        if len(references) > 1 and _fits(references, max_bytes):
            return references
        _shorten_parts(slimmed[last], "content")
        if _fits(slimmed, max_bytes):
            return slimmed
        if _fits(references, max_bytes):
            return references
        references[last] = reference
    return references if _fits(references, max_bytes) else []


def _shorten_snapshot(event: dict[str, Any], budget: int) -> dict[str, Any]:
    """Make a bounded copy of a large, repeated non-delta payload."""
    if "response" in event:
        response = dict(event["response"])
        snapshot = {**event, "response": response}
        output = response.pop("output", [])
        response["output"] = []
        response["model"] = _truncate(response.get("model", ""), _SLIM_TEXT_CHARS)
        if error := response.get("error"):
            response["error"] = {
                **error,
                "message": _truncate(error.get("message", ""), _SLIM_TEXT_CHARS),
            }
        available = budget - len(encode_json(snapshot)) + 2  # replace the empty []
        response["output"] = slim_output_items(output, available)
        return snapshot

    snapshot = copy.deepcopy(event)
    if "item" in snapshot:
        item = snapshot["item"]
        for field in ("output", "summary", "content"):
            _shorten_parts(item, field)
        if item.get("arguments"):
            _omit_arguments(item)
    elif "arguments" in snapshot:
        _omit_arguments(snapshot)
    else:
        part = snapshot.get("part", snapshot)
        if "text" in part:
            part["text"] = _truncate(part["text"], _SLIM_TEXT_CHARS)
    if len(encode_json(snapshot)) > budget:
        # Tool items already carry the complete locations. Keep whole
        # annotations when an answer repeats many earlier citations.
        item = snapshot.get("item", {})
        for part in [snapshot.get("part", {}), *item.get("content", [])]:
            if not isinstance(part, dict) or not part.get("annotations"):
                continue
            refs = part["annotations"]
            part["annotations"] = []
            part["annotations_truncated"] = True
            remaining = budget - len(encode_json(snapshot))
            for ref in refs:
                remaining -= len(encode_json(ref)) + 1
                if remaining < 0:
                    break
                part["annotations"].append(ref)
    return snapshot


def format_sse_event(event: dict[str, Any]) -> str:
    """Serialize one event, checking the entire UTF-8 frame including delimiters.

    Split deltas before assigning sequence numbers. Only repeated snapshots
    may be shortened here; never cut the serialized JSON or a live delta.
    """
    prefix = f"event: {event.get('type', 'unknown')}\ndata: "
    budget = SSE_LINE_BYTE_LIMIT - len(prefix.encode()) - 2
    data = encode_json(event)
    if len(data) > budget:
        data = encode_json(_shorten_snapshot(event, budget))
        if len(data) > budget:
            raise ValueError("SSE event exceeds the UTF-8 byte limit")
    return f"{prefix}{data.decode()}\n\n"


# =============================================================================
# Response Lifecycle Events
# =============================================================================


def create_response_created_event(
    response_id: str,
    model: str,
    sequence_number: int = 1,
) -> dict[str, Any]:
    """Event: response.created.

    Emitted when a response starts.
    Per spec: The first event in a response stream.
    """
    return {
        "type": "response.created",
        "sequence_number": sequence_number,
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": time.time(),
            "model": model,
            "status": "in_progress",
            "output": [],
        },
    }


def create_response_completed_event(
    sequence_number: int,
    response_id: str,
    model: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Event: response.completed.

    Emitted when a response finishes successfully.
    """
    return {
        "type": "response.completed",
        "sequence_number": sequence_number,
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": time.time(),
            "model": model,
            "status": "completed",
            "output": slim_output_items(output),
            "usage": usage,
        },
    }


def create_response_failed_event(
    sequence_number: int,
    response_id: str,
    model: str,
    error: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.failed.

    Emitted when a response encounters an error.
    """
    return {
        "type": "response.failed",
        "sequence_number": sequence_number,
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": time.time(),
            "model": model,
            "status": "failed",
            "output": [],
            "error": error,
        },
    }


def create_response_incomplete_event(
    sequence_number: int,
    response_id: str,
    model: str,
    output: list[dict[str, Any]],
    error: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.incomplete.

    Emitted when a response is interrupted but has partial output.
    Per Open Responses spec and OpenWebUI v0.9.0: clients should
    display partial results and offer regeneration.
    """
    return {
        "type": "response.incomplete",
        "sequence_number": sequence_number,
        "response": {
            "id": response_id,
            "object": "response",
            "created_at": time.time(),
            "model": model,
            "status": "incomplete",
            "output": slim_output_items(output),
            "error": error,
        },
    }


# =============================================================================
# Output Item Events
# =============================================================================


def create_output_item_added_event(
    sequence_number: int,
    output_index: int,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.output_item.added.

    Emitted when a new output item starts.
    Per spec: First event for each item, contains item with minimal fields.
    """
    return {
        "type": "response.output_item.added",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "item": item,
    }


def create_output_item_done_event(
    sequence_number: int,
    output_index: int,
    item: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.output_item.done.

    Emitted when an output item is complete.
    Per spec: Final event for each item, contains complete item.
    """
    return {
        "type": "response.output_item.done",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "item": item,
    }


# =============================================================================
# Content Part Events (for message items)
# =============================================================================


def create_content_part_added_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    part: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.content_part.added.

    Emitted when a content part starts within a message item.
    Per spec: MUST be emitted before any delta events for that content.
    """
    return {
        "type": "response.content_part.added",
        "sequence_number": sequence_number,
        "item_id": item_id,
        "output_index": output_index,
        "content_index": content_index,
        "part": part,
    }


def create_output_text_delta_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    delta: str,
) -> dict[str, Any]:
    """Event: response.output_text.delta.

    Emitted for each chunk of text output.
    Per spec: Delta event representing incremental text change.
    """
    return {
        "type": "response.output_text.delta",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "delta": delta,
    }


def create_output_text_done_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    text: str,
) -> dict[str, Any]:
    """Event: response.output_text.done.

    Emitted when a text content part is complete.
    Per spec: Contains the full accumulated text.
    """
    return {
        "type": "response.output_text.done",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "text": text,
    }


def create_content_part_done_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    part: dict[str, Any],
) -> dict[str, Any]:
    """Event: response.content_part.done.

    Emitted when a content part is complete.
    Per spec: Final event for a content part, contains complete part.
    """
    return {
        "type": "response.content_part.done",
        "sequence_number": sequence_number,
        "item_id": item_id,
        "output_index": output_index,
        "content_index": content_index,
        "part": part,
    }


# =============================================================================
# Function Call Events
# =============================================================================


def create_function_call_arguments_delta_event(
    sequence_number: int,
    output_index: int,
    item_id: str,
    delta: str,
) -> dict[str, Any]:
    """Event: response.function_call_arguments.delta.

    Emitted for each chunk of function call arguments (JSON string).
    """
    return {
        "type": "response.function_call_arguments.delta",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "item_id": item_id,
        "delta": delta,
    }


def create_function_call_arguments_done_event(
    sequence_number: int,
    output_index: int,
    item_id: str,
    arguments: str,
) -> dict[str, Any]:
    """Event: response.function_call_arguments.done.

    Emitted when function call arguments are complete.
    Per spec: Contains the full JSON arguments string.
    """
    return {
        "type": "response.function_call_arguments.done",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "item_id": item_id,
        "arguments": arguments,
    }


# =============================================================================
# Reasoning Summary Events (Open Responses API spec)
# =============================================================================


def create_reasoning_summary_text_delta_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    delta: str,
) -> dict[str, Any]:
    """Event: response.reasoning_summary_text.delta.

    Emitted for each chunk of reasoning summary text.
    Per Open Responses API spec, reasoning items contain summary
    text parts that explain the model's thinking process.
    """
    return {
        "type": "response.reasoning_summary_text.delta",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "delta": delta,
    }


def create_reasoning_summary_text_done_event(
    sequence_number: int,
    output_index: int,
    content_index: int,
    item_id: str,
    text: str,
) -> dict[str, Any]:
    """Event: response.reasoning_summary_text.done.

    Emitted when a reasoning summary text part is complete.
    Contains the full accumulated reasoning text.
    """
    return {
        "type": "response.reasoning_summary_text.done",
        "sequence_number": sequence_number,
        "output_index": output_index,
        "content_index": content_index,
        "item_id": item_id,
        "text": text,
    }


# =============================================================================
# Non-Streaming Response Helper
# =============================================================================


def create_non_streaming_response(
    response_id: str,
    model: str,
    output: list[dict[str, Any]],
    usage: dict[str, Any] | None = None,
    error: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Create a complete non-streaming response object.

    This is used for non-streaming requests where the entire response
    is returned at once.
    """
    result = {
        "id": response_id,
        "object": "response",
        "created_at": time.time(),
        "model": model,
        "status": ("incomplete" if output else "failed") if error else "completed",
        "output": output,
        "usage": usage,
    }
    if error:
        result["error"] = error
    return result
