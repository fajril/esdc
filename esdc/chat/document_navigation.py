"""Bounded adapters over the local corpus index."""

import hashlib
import hmac
import json
import logging
import secrets
from contextlib import closing
from typing import Any

from esdc.chat.evidence import (
    EvidenceText,
    access_scope,
    citation_label,
    unique_sources,
)
from esdc.chat.tool_output import CLIENT_RESULT_CHARS, MAX_TOOL_RESULT_CHARS
from esdc.configs import Config
from esdc.pod_registry.store import get_sqlite_readonly_connection
from esdc.sql_worker import check_cancelled

logger = logging.getLogger(__name__)
_KEY = secrets.token_bytes(32)
# Reserve 8 KiB of a 128 KiB SSE line for the event envelope and IDs.
_CLIENT_BYTES = 120 * 1024


def _encode(data: Any) -> str:
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True)


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def _views(data: dict, start: int, token: Any) -> str:
    """Fit one native page to both envelopes without changing its request.

    A split inside the page resumes by re-reading that same page and checking
    its signed digest. At page boundaries the original corpus cursor suffices.
    """
    text = data["text"]
    refs = data["sources"]
    sections = data.get("sections")
    lines = text.split("\n") if sections is not None else []
    spans = []
    pos = 0
    if sections is None:
        for ref in refs:
            length = ref["end_char"] - ref["start_char"]
            # Search joins non-contiguous hits with a single newline. Never
            # infer a position by searching for the first matching quotation.
            if _digest(text[pos : pos + length]) != ref["quote_sha256"]:
                if text[pos : pos + 1] != "\n":
                    raise ValueError("Invalid quote")
                pos += 1
            if length <= 0 or _digest(text[pos : pos + length]) != ref["quote_sha256"]:
                raise ValueError("Invalid quote")
            spans.append((pos, pos + length, ref))
            pos += length
        size = len(text)
    else:
        size = len(sections)

    def render(end: int) -> str:
        page = dict(data)
        if sections is not None:
            page["sections"] = sections[start:end]
            page["text"] = "\n".join(lines[start:end])
            ids = {s["section_id"] for s in page["sections"]}
            visible = [r for r in refs if r.get("section_id") in ids]
        else:
            page["text"] = text[start:end]
            visible = []
            for left, right, ref in spans:
                a, b = max(left, start), min(right, end)
                if a < b:
                    visible.append(
                        {
                            **ref,
                            "start_char": ref["start_char"] + a - left,
                            "end_char": ref["start_char"] + b - left,
                            "quote_sha256": _digest(text[a:b]),
                        }
                    )
        if end < size:
            page.update(truncated=True, cursor=token(end), complete=False)
        page["sources"] = visible
        page["citations"] = [citation_label(ref) for ref in visible]
        return _encode(page)

    def fits(value: str, limit: int) -> bool:
        if len(value) > limit:
            return False
        if limit == MAX_TOOL_RESULT_CHARS:
            return True
        # The SSE event includes the escaped output and duplicate first source.
        page = json.loads(value)
        refs = page["sources"]
        return len(_encode([value, refs, refs[:1]]).encode()) <= _CLIENT_BYTES

    def fit(limit: int, high: int) -> tuple[str, int]:
        low = start
        while low < high:
            mid = (low + high + 1) // 2
            if fits(render(mid), limit):
                low = mid
            else:
                high = mid - 1
        if low == start:
            raise ValueError("Location metadata exceeds budget")
        return render(low), low

    client, end = render(size), size
    if not fits(client, CLIENT_RESULT_CHARS):
        client, end = fit(CLIENT_RESULT_CHARS, end)
    if len(client) <= MAX_TOOL_RESULT_CHARS:
        return client
    model, _ = fit(MAX_TOOL_RESULT_CHARS, end)
    return EvidenceText(client, model=model)


def _failure(status: str, message: str) -> str:
    return json.dumps(
        {
            "status": status,
            "text": message,
            "sources": [],
            "complete": False,
            "truncated": False,
            "cursor": None,
            "warnings": [message],
        }
    )


def navigate(
    operation: str, doc_id: str, cursor: str | None, max_chars: int, **options: Any
) -> str:
    if not Config.get_iris_config()["document_navigation"]:
        return _failure("not_available", "Document navigation is disabled.")
    if not doc_id.strip() or not 1 <= max_chars <= CLIENT_RESULT_CHARS:
        return _failure("error", "Invalid doc_id or max_chars.")
    try:
        from esdc.corpus import navigation

        reader = getattr(navigation, operation)
        conn = get_sqlite_readonly_connection()
        if conn is None:
            return _failure("not_available", "Document database is unavailable.")
        with closing(conn):
            conn.execute("BEGIN")
            scope = access_scope.get()

            start, native = 0, cursor
            split = cursor if cursor and cursor.startswith("v1.") else None
            if split:
                fields = split.split(".", 3)
                if (
                    len(split) > 256
                    or len(fields) != 4
                    or not fields[1].isascii()
                    or not fields[1].isdigit()
                ):
                    return _failure("stale", "Invalid continuation.")
                start, native = int(fields[1]), fields[3] or None
            check_cancelled()
            data = dict(
                reader(
                    conn,
                    doc_id,
                    cursor=native,
                    max_chars=max_chars,
                    access_scope=scope,
                    **options,
                )
            )
            check_cancelled()
            database = conn.execute("PRAGMA database_list").fetchone()[2]
            binding = _digest(
                _encode(
                    [
                        database,
                        operation,
                        doc_id,
                        options,
                        max_chars,
                        scope,
                        native,
                        data,
                    ]
                )
            )

            def token(end: int) -> str:
                mac = hmac.digest(_KEY, f"{binding}:{end}".encode(), "sha256").hex()
                return f"v1.{end}.{mac}.{native or ''}"

            if split and not hmac.compare_digest(token(start).encode(), split.encode()):
                return _failure("stale", "Continuation no longer matches this request.")
            usable = data["status"] in ("success", "ok", "partial")
            refs = unique_sources(data.get("sources")) if usable else []
            if any(ref.get("doc_id") != doc_id for ref in refs):
                return _failure("error", "Mismatched document location.")
            data["sources"] = refs
            data.setdefault(
                "complete",
                usable
                and data["status"] != "partial"
                and not data.get("truncated")
                and not data.get("warnings"),
            )
            return _views(data, start, token)
    except (ImportError, FileNotFoundError):
        return _failure("not_available", "Document index is unavailable.")
    except Exception as exc:
        logger.warning("Document navigation failed: %s", type(exc).__name__)
        return _failure(
            "error", "Cannot read this location. Check the document and cursor."
        )
