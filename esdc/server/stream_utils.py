"""Shared streaming utilities for SSE responses."""

import json
from collections.abc import Generator
from typing import Any

# Open WebUI uses aiohttp's 64 KiB StreamReader (128 KiB line limit).
# Keep room for event names, IDs, indexes, the sequence number and framing.
SSE_LINE_BYTE_LIMIT = 131_072
MAX_DELTA_BYTES = SSE_LINE_BYTE_LIMIT - 1024


def encode_json(value: Any) -> bytes:
    """Encode compact JSON, escaping even unpaired provider surrogates."""
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode(
        "utf-8", "backslashreplace"
    )


def chunk_text(text: str, chunk_size: int = 3) -> Generator[str, None, None]:
    """Split text into small character-level chunks for streaming.

    This ensures markdown tokens (##, **, |, etc.) are never split
    across SSE chunks, preventing rendering issues in clients.

    Args:
        text: Text to chunk
        chunk_size: Characters per chunk (default 3 for markdown safety)

    Yields:
        Text chunks of approximately chunk_size characters

    Example:
        >>> list(chunk_text("## Header", chunk_size=3))
        ['## ', 'Hea', 'der']
    """
    for i in range(0, len(text), chunk_size):
        yield text[i : i + chunk_size]


def chunk_json(
    json_str: str, chunk_size: int = MAX_DELTA_BYTES
) -> Generator[str, None, None]:
    """Split a string into lossless deltas that fit after JSON escaping.

    ``chunk_size`` is an optional tighter character limit. In the common case
    (a token or a small argument object) yield once without serializing twice:
    one code point takes at most six bytes, including control escapes.
    """
    chunk_size = min(chunk_size, MAX_DELTA_BYTES)
    for i in range(0, len(json_str), chunk_size):
        chunk = json_str[i : i + chunk_size]
        if len(chunk) > MAX_DELTA_BYTES // 6:
            encoded = encode_json(chunk)
            if len(encoded) - 2 > MAX_DELTA_BYTES:
                yield from chunk_json(chunk, (len(chunk) + 1) // 2)
                continue
        yield chunk
