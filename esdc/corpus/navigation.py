"""Bounded, offline readers over an authorized SQLite documents connection.

The caller enforces document access before opening the reader. Scope binds
continuations and evidence to that authorization; it is not an ACL.
"""

import hmac
import json
import re
import secrets
import sqlite3

from esdc.configs import Config

from .citations import LETTER_QUERY_RE, normalize_letter_number
from .document_index import (
    backfill_document_index as backfill_document_index,
)
from .document_index import (
    current,
    digest,
    load,
    snapshot,
)
from .document_index import (
    parse_sections as parse_sections,
)

_KEY = secrets.token_bytes(32)
_MAX_CHARS = 40_000


def _result(status, text="", sources=None, warnings=(), cursor=None, **extra):
    return dict(
        status=status,
        text=text,
        sources=sources or [],
        warnings=list(warnings),
        truncated=cursor is not None,
        cursor=cursor,
        **extra,
    )


def _token(binding, index, offset):
    body = f"{index}:{offset}"
    mac = hmac.digest(_KEY, f"{binding}:{body}".encode(), "sha256").hex()
    return f"{body}:{mac}"


def _positive(value):
    return type(value) is int and value > 0


def _read(conn, doc_id, operation, params, cursor, max_chars, scope):
    if not Config.get_iris_config().get("document_navigation", True):
        return _result("not_available", "Document navigation is disabled.")
    if (
        not _positive(max_chars)
        or not isinstance(scope, str)
        or not isinstance(doc_id, str)
    ):
        return _result("error", "Invalid request.")
    try:
        with snapshot(conn):
            doc = load(conn, doc_id)
            if not doc:
                return _result("no_results", "Document unavailable.")
            if current(conn, doc) is False:
                return _result("stale", "Document index changed; refresh the index.")
            database = conn.execute("PRAGMA database_list").fetchone()[2] or id(conn)
        # The client and model fit the same continuation to different view budgets.
        binding = json.dumps([database, doc.generation, operation, params, scope])
        index = offset = 0
        if cursor is not None:
            if (
                not isinstance(cursor, str)
                or len(cursor) > 100
                or not re.fullmatch(r"\d+:\d+:[a-f0-9]{64}", cursor)
            ):
                return _result("stale", "Invalid cursor.")
            index, offset = map(int, cursor.split(":")[:2])
            if not hmac.compare_digest(_token(binding, index, offset), cursor):
                return _result("stale", "Cursor does not match this request.")
        return _render(
            doc,
            operation,
            params,
            binding,
            index,
            offset,
            min(max_chars, _MAX_CHARS),
            scope,
        )
    except sqlite3.Error:
        return _result("error", "Document index unavailable.")
    except (ValueError, TypeError, OverflowError):
        return _result("error", "Invalid request or source.")


def _matches(doc, query, start, end):
    """Exact passages first. Fall back to all terms in a single short passage."""
    if LETTER_QUERY_RE.fullmatch(query.strip()):
        key = normalize_letter_number(query)
        matches = (
            m
            for m in LETTER_QUERY_RE.finditer(doc.markdown, start, end)
            if normalize_letter_number(m[0]) == key
        )
    else:
        # Match on original text: Unicode case folding can change string length.
        pattern = re.compile(r"\s+".join(map(re.escape, query.split())), re.I)
        matches = pattern.finditer(doc.markdown, start, end)
    previous = start
    for match in matches:
        if match.start() < previous:
            continue
        left = max(previous, match.start() - 120)
        right = min(end, match.end() + 180)
        yield left, right
        previous = right
    if previous != start or LETTER_QUERY_RE.search(query):
        return
    terms = set(re.findall(r"\w+", query.casefold()))
    if not 2 <= len(terms) <= 32:
        return
    positions = {}
    for word in re.compile(r"\w+").finditer(doc.markdown, start, end):
        token = word[0].casefold()
        if token not in terms or word.start() < previous:
            continue
        positions[token] = word.start()
        if len(positions) == len(terms) and word.end() - min(positions.values()) <= 400:
            left = max(previous, min(positions.values()) - 60)
            previous = min(end, word.end() + 120)
            yield left, previous
            positions.clear()


def _path(doc, section):
    titles = []
    while section:
        titles.append(section["title"][:256])
        section = doc.by_id.get(section["parent_id"])
    return list(reversed(titles))


def _render(doc, operation, params, binding, index, offset, budget, scope):
    section_id = params.get("section_id") or params.get("parent_id")
    section = doc.by_id.get(section_id)
    if section_id is not None and section is None:
        return _result("stale", "Section is not in this document version.")
    if not doc.sections:
        return _result("no_results", warnings=doc.warnings)
    start, end = (
        (section["start_char"], section["end_char"])
        if section
        else (0, len(doc.markdown))
    )
    extra = {}
    limit = 100
    nodes = []
    if operation == "structure":
        depth = params["depth"]
        if not _positive(depth):
            return _result("error", "Invalid depth.")
        base = section["depth"] if section else 0
        nodes = [
            s
            for s in doc.sections
            if start <= s["start_char"] < end and base < s["depth"] <= base + depth
        ]
        extra["sections"] = []
        ranges = [(s["start_char"], s["end_char"]) for s in nodes]
    elif operation == "pages":
        first, last = params["start_page"], params["end_page"]
        if not _positive(first) or not _positive(last) or last < first:
            return _result("error", "Invalid physical page range.")
        if not doc.pages or last > len(doc.pages):
            return _result(
                "not_available",
                "Physical pages unavailable; use get_document_structure.",
                warnings=doc.warnings,
            )
        ranges = [(p["start_char"], p["end_char"]) for p in doc.pages[first - 1 : last]]
        limit = 20
    elif operation == "search":
        query = params["query"]
        if (
            not isinstance(query, str)
            or not query.strip()
            or len(query) > 1024
            or not _positive(params["limit"])
        ):
            return _result("error", "Invalid query or limit.")
        limit = min(params["limit"], 50)
        ranges = _matches(doc, query, start, end)
    else:
        if not section:
            return _result("error", "section_id is required.")
        extra["title_path"] = _path(doc, section)
        ranges = [(start, end)]

    text = ""
    sources = []
    continuation = None
    for i, (left, right) in enumerate(ranges):
        if i < index:
            continue
        separator = "\n" if text and operation in {"structure", "search"} else ""
        remaining = budget - len(text) - len(separator)
        if i - index >= limit or remaining <= 0 or len(sources) >= 100:
            continuation = _token(binding, i, 0)
            break
        if operation == "structure":
            node = nodes[i]
            line = f"{node['section_id']} · {node['title'][:512]}"
            piece = line[offset : offset + remaining]
            extra["sections"].append({**node, "title": node["title"][:512]})
            # Only the displayed title, never the unseen body, is evidence.
            name_start = len(line) - len(node["title"][:512])
            title_pos = node["title_char"]
            if title_pos is not None and offset + len(piece) > name_start:
                a = title_pos + max(0, offset - name_start)
                b = title_pos + offset + len(piece) - name_start
                sources.extend(doc.segments(a, b))
            if offset + len(piece) < len(line):
                continuation = _token(binding, i, offset + len(piece))
        else:
            stop = min(right, left + offset + remaining)
            for ref in doc.segments(left + offset, stop):
                sources.append(ref)
                if len(sources) >= 100:
                    stop = ref["end_char"]
                    break
            piece = doc.markdown[left + offset : stop]
            if stop < right:
                continuation = _token(binding, i, stop - left)
        text += separator + piece
        if continuation:
            break
        offset = 0
    if scope:
        for ref in sources:
            ref["scope_sha256"] = digest(scope)
    return _result(
        "success" if text else "no_results",
        text,
        sources,
        doc.warnings,
        continuation,
        **extra,
    )


def verify_citation(
    conn: sqlite3.Connection, ref: dict, quote: str | None = None, *, access_scope=""
) -> bool:
    """Reconstruct one exact location. Reject changed version, scope or origin."""
    try:
        if ref.get("scope_sha256") != (digest(access_scope) if access_scope else None):
            return False
        with snapshot(conn):
            doc = load(conn, ref["doc_id"])
            if not doc or current(conn, doc) is False:
                return False
        a, b = ref["start_char"], ref["end_char"]
        if (
            type(a) is not int
            or type(b) is not int
            or not 0 <= a < b <= len(doc.markdown)
        ):
            return False
        if quote is not None and doc.markdown[a:b] != quote:
            return False
        expected = next(doc.segments(a, b))
        return all(k in ref and ref[k] == v for k, v in expected.items())
    except (KeyError, AttributeError, TypeError, ValueError, sqlite3.Error):
        return False


def get_document_structure(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    parent_id=None,
    depth=1,
    cursor=None,
    max_chars=10_000,
    access_scope="",
) -> dict:
    return _read(
        conn,
        doc_id,
        "structure",
        {"parent_id": parent_id, "depth": depth},
        cursor,
        max_chars,
        access_scope,
    )


def search_within_document(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    query,
    section_id=None,
    limit=5,
    cursor=None,
    max_chars=10_000,
    access_scope="",
) -> dict:
    return _read(
        conn,
        doc_id,
        "search",
        {"query": query, "section_id": section_id, "limit": limit},
        cursor,
        max_chars,
        access_scope,
    )


def read_document_section(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    section_id,
    cursor=None,
    max_chars=10_000,
    access_scope="",
) -> dict:
    return _read(
        conn,
        doc_id,
        "section",
        {"section_id": section_id},
        cursor,
        max_chars,
        access_scope,
    )


def read_document_pages(
    conn: sqlite3.Connection,
    doc_id: str,
    *,
    start_page,
    end_page=None,
    cursor=None,
    max_chars=10_000,
    access_scope="",
) -> dict:
    return _read(
        conn,
        doc_id,
        "pages",
        {
            "start_page": start_page,
            "end_page": start_page if end_page is None else end_page,
        },
        cursor,
        max_chars,
        access_scope,
    )
