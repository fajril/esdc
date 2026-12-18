"""Detect OpenWebUI ancillary requests (title/tag generation).

OpenWebUI sends these as stream=False requests with a single
user message starting with '### Task:'. They should bypass the
full agent pipeline to avoid loading the 18K system prompt,
running query classification, and potentially executing tools.

Two types of ancillary requests:
- Title: "Generate a concise, 3-5 word title..."
- Tags: "Generate 1-3 broad tags categorizing..."
"""

import time
import uuid

from esdc.server.message_utils import get_field


def is_ancillary_request(input_messages: str | list) -> bool:
    """Check if a request is an OpenWebUI ancillary request.

    Matches any single-message input starting with '### Task:'.
    This covers title generation, tag generation, and any future
    OpenWebUI ancillary request types.

    Returns True only for ancillary requests that should bypass
    the agent pipeline.
    """
    text = _extract_text_from_input(input_messages)
    if not text:
        return False
    return text.strip().startswith("### Task:")


def is_title_generation_request(input_messages: str | list) -> bool:
    """Backward-compatible alias for is_ancillary_request.

    Previously this only matched title requests. Now it matches
    all ### Task: requests (title, tags, and future types).
    """
    return is_ancillary_request(input_messages)


def get_ancillary_type(input_messages: str | list) -> str | None:
    """Determine the type of ancillary request.

    Returns:
        "title" if this is a title generation request
        "tags" if this is a tag generation request
        "other" if it's an unknown ### Task: type
        None if not an ancillary request
    """
    text = _extract_text_from_input(input_messages)
    if not text or not text.strip().startswith("### Task:"):
        return None

    # A title mentioned in chat history must not change a tag request.
    lower = text[:4096].lower().partition("user:")[0].partition("<chat_history>")[0]
    if "title" in lower:
        return "title"
    if "tag" in lower:
        return "tags"
    return "other"


def extract_user_query(input_messages: str | list) -> str:
    r"""Extract the original first user query from an ancillary request.

    Handles OpenWebUI payloads that contain the entire chat history.
    Uses case-insensitive matching for USER:.

    Returns the first user query portion, or the full text as fallback.
    """
    text = _extract_text_from_input(input_messages)
    if not text:
        return ""

    lower = text.lower()
    if "user:" in lower:
        user_start = lower.find("user:")
        text_after = text[user_start + 5 :]

        end_positions = []
        text_after_lower = text_after.lower()
        for marker in (
            "\nassistant:",
            "\n<chat_history>",
            "\nuser:",
            "\ntitle:",
            "\ntags:",
            "\n\ntitle:",
            "\n\ntags:",
        ):
            pos = text_after_lower.find(marker)
            if pos != -1:
                end_positions.append(pos)
        if end_positions:
            query = text_after[: min(end_positions)].strip()
            query = query.replace("</chat_history>", "").strip()
            return query
        return text_after.replace("</chat_history>", "").strip()

    return text


def extract_user_query_from_title_request(input_messages: str | list) -> str:
    """Backward-compatible alias for extract_user_query."""
    return extract_user_query(input_messages)


def create_title_sync_response(title: str, response_id: str) -> dict:
    """Create a non-streaming Responses API response for title generation."""
    return _ancillary_response(title, response_id)


def create_tags_sync_response(tags: str, response_id: str) -> dict:
    """Create a non-streaming Responses API response for tag generation."""
    return _ancillary_response(tags, response_id)


def _ancillary_response(text: str, response_id: str) -> dict:
    msg_id = f"msg_{uuid.uuid4().hex[:24]}"
    return {
        "id": response_id,
        "object": "response",
        "created_at": time.time(),
        "model": "iris",
        "status": "completed",
        "output": [
            {
                "type": "message",
                "id": msg_id,
                "status": "completed",
                "role": "assistant",
                "content": [
                    {
                        "type": "output_text",
                        "text": text,
                    }
                ],
            }
        ],
        "usage": {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0},
    }


def create_title_stream_events(
    title: str, response_id: str, model: str = "iris"
) -> list[str]:
    """Create SSE events for a title generation streaming response.

    Returns a list of SSE-formatted event strings that can be yielded
    by the streaming endpoint.
    """
    return _create_ancillary_stream_events(title, response_id, model)


def create_tags_stream_events(
    tags: str, response_id: str, model: str = "iris"
) -> list[str]:
    """Create SSE events for a tag generation streaming response."""
    return _create_ancillary_stream_events(tags, response_id, model)


def create_ancillary_chat_response(content: str) -> dict:
    """Create a Chat Completions response for ancillary requests.

    Returns an OpenAI-compatible non-streaming response dict.
    """
    return {
        "id": f"chatcmpl-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": "iris",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": content,
                },
                "finish_reason": "stop",
            }
        ],
    }


def create_ancillary_chat_stream_chunks(content: str) -> list[str]:
    """Create Chat Completions streaming chunks for ancillary requests.

    Returns a list of JSON-encoded chunk strings.
    """
    from esdc.server.agent_wrapper import _encode_chunks, create_openai_chunk

    envelope = create_openai_chunk()
    return [
        *_encode_chunks(envelope, "content", content, first=True),
        *_encode_chunks(envelope, "content", "", "stop"),
    ]


def _create_ancillary_stream_events(
    text: str, response_id: str, model: str = "iris"
) -> list[str]:
    """Create SSE events for any ancillary streaming response."""
    from esdc.server.responses_events import (
        create_response_completed_event,
        create_response_created_event,
        format_sse_event,
    )
    from esdc.server.responses_wrapper import _ResponseOutput

    output = _ResponseOutput(stream=True)
    created = create_response_created_event(response_id, model, output.seq.next())
    payloads = [created]
    payloads.extend(output.consume({"type": "token", "content": text}, limited=False))
    payloads.extend(output.close_text())
    completed = create_response_completed_event(
        output.seq.next(), response_id, model, output.items
    )
    completed["response"]["created_at"] = created["response"]["created_at"]
    payloads.append(completed)
    return [format_sse_event(event) for event in payloads]


def _extract_text_from_input(input_messages: str | list) -> str:
    """Extract text content from various input formats.

    Handles:
    - Plain strings
    - Responses API format: list of dicts with 'content' field
    - Chat Completions format: list of Message-like objects with 'content' field
    """
    if isinstance(input_messages, str):
        return input_messages

    if isinstance(input_messages, list):
        if len(input_messages) != 1:
            return ""

        content = get_field(input_messages[0], "content", "")

        if isinstance(content, list):
            return " ".join(
                part if isinstance(part, str) else str(get_field(part, "text") or "")
                for part in content
            )

        return str(content) if content else ""

    return ""
