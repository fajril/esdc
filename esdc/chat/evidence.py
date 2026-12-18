"""Evidence exchanged by read-only tools, chat and the Responses API."""

import hashlib
import json
from contextvars import ContextVar
from typing import Any, TypedDict

# Set by the trusted caller. Never expose the scope as a model argument.
access_scope: ContextVar[str] = ContextVar("evidence_access_scope", default="")


class EvidenceRef(TypedDict, total=False):
    resource_type: str
    resource_id: str
    doc_id: str
    markdown_sha256: str
    generation: str
    scope_sha256: str
    section_id: str | None
    start_char: int
    end_char: int
    start_page: int | None
    end_page: int | None
    method: str
    quote_sha256: str
    table: str
    row_key: dict[str, Any]
    aggregation: str
    revision: str
    period: str
    query_sha256: str
    filters: dict[str, Any]
    unit: str
    version: str
    rule_id: str
    yaml_path: str
    source: str | dict[str, Any]
    target: dict[str, Any]
    src_type: str
    src_id: str
    dst_type: str
    dst_id: str
    rel: str
    confidence: float
    direction: str
    valid_from: str | None
    valid_to: str | None
    evidence: str | list[dict[str, Any]] | None


class EvidenceResult(TypedDict, total=False):
    status: str
    text: str
    result: Any
    sources: list[EvidenceRef]
    complete: bool
    warnings: list[str]
    truncated: bool
    cursor: str | None


class EvidenceText(str):
    """Keep string invocation compatible while carrying a separately paged view."""

    model: str | None
    sources: list[EvidenceRef] | None

    def __new__(
        cls,
        text: str,
        *,
        model: str | None = None,
        sources: list[EvidenceRef] | None = None,
    ):
        value = super().__new__(cls, text)
        value.model = model
        value.sources = sources
        return value


def source_key(ref: dict[str, Any]) -> str:
    """A repeated document location is one citation even with different labels."""
    if ref.get("resource_type") == "document" and ref.get("doc_id"):
        keys = (
            "doc_id",
            "markdown_sha256",
            "section_id",
            "start_char",
            "end_char",
            "start_page",
            "end_page",
            "quote_sha256",
        )
        return json.dumps([ref.get(key) for key in keys], default=str)
    return json.dumps(ref, sort_keys=True, default=str)


def unique_sources(refs: Any) -> list[dict[str, Any]]:
    if not isinstance(refs, list):
        return []
    unique = {}
    for raw in refs:
        if not isinstance(raw, dict) or not raw:
            continue
        ref = dict(raw)
        if ref.get("rel"):
            ref.setdefault("resource_type", "relation")
            ref.setdefault("resource_id", str(ref.get("edge_id") or ref["rel"]))
        elif ref.get("doc_id"):
            ref.setdefault("resource_type", "document")
            ref.setdefault("resource_id", ref["doc_id"])
        unique.setdefault(source_key(ref), ref)
    return list(unique.values())


def citation_label(ref: dict[str, Any]) -> str:
    parts = [str(ref["doc_id"])]
    if section := ref.get("section_id"):
        parts.append(f"§{section}")
    if page := ref.get("start_page"):
        end = ref.get("end_page")
        parts.append(f"hlm. {page}" + (f"–{end}" if end and end != page else ""))
    elif ref.get("start_char") is not None and ref.get("end_char") is not None:
        parts.append(f"kar. {ref['start_char']}–{ref['end_char']}")
    return "[" + " · ".join(parts) + "]"


def legacy_document_source(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Use only the exact Markdown delivered in this view of the offset reader."""
    text = doc.get("markdown")
    if not doc.get("doc_id") or not isinstance(text, str) or not text:
        return []
    start = doc.get("offset", 0)
    if type(start) is not int or start < 0:
        return []
    ref = {
        "doc_id": doc["doc_id"],
        "start_char": start,
        "end_char": start + len(text),
        "quote_sha256": hashlib.sha256(text.encode()).hexdigest(),
    }
    if doc.get("markdown_sha256"):
        ref["markdown_sha256"] = doc["markdown_sha256"]
    return unique_sources([ref])


def search_sources(payload: dict[str, Any]) -> list[dict[str, Any]]:
    """Only include intact chunk segments actually returned in this preview."""
    refs = []
    for hit in payload.get("results") or []:
        if not isinstance(hit, dict) or not isinstance(hit.get("chunk_text"), str):
            continue
        text = hit["chunk_text"]
        for ref in unique_sources(hit.get("sources")):
            a, b = ref.get("chunk_start"), ref.get("chunk_end")
            if (
                ref.get("doc_id") == hit.get("doc_id")
                and type(a) is int
                and type(b) is int
                and 0 <= a < b <= len(text)
                and hashlib.sha256(text[a:b].encode()).hexdigest()
                == ref.get("quote_sha256")
            ):
                if scope := access_scope.get():
                    ref["scope_sha256"] = hashlib.sha256(scope.encode()).hexdigest()
                refs.append(ref)
    return unique_sources(refs)


def sql_source(query: str) -> dict[str, Any]:
    """Identify the exact SELECT without copying SQL literals into citations."""
    from esdc.data_cache import sql_metadata

    table = sql_metadata(query).source_table
    ref = {
        "resource_type": "sql_query",
        "resource_id": table or "chat_database",
        "query_sha256": hashlib.sha256(query.encode()).hexdigest(),
        "method": "SELECT",
    }
    if table:
        ref["table"] = table
    return ref
