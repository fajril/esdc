"""Bounded extraction windows in canonical Markdown character coordinates."""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass

from esdc.knowledge.extractor import ExtractionResult
from esdc.knowledge.guideline import Guideline, build_extraction_prompt

_PAGE = re.compile(r"<!--\s*page\s+\d+[^>]*-->", re.I)
_HEADER = re.compile(r"(?m)^[^\n]*\|[^\n]*\n[ \t|:-]*---[ \t|:-]*$")
_VERSION = "markdown-sections-1"


@dataclass(frozen=True)
class Segment:
    section_id: str
    start: int
    end: int
    context: str


def _parts(text: str) -> Iterator[Segment]:
    from esdc.corpus.navigation import parse_sections

    sections = parse_sections(text)
    by_id = {s["section_id"]: s for s in sections}
    cuts = {0, len(text)}
    for s in sections:
        if not 0 <= s["start_char"] <= s["end_char"] <= len(text):
            raise ValueError("invalid section range")
        cuts.update((s["start_char"], s["end_char"]))
    breaks = sorted(cuts)
    for start, end in zip(breaks, breaks[1:], strict=False):
        if not _PAGE.sub("", text[start:end]).strip():
            continue
        owner = max(
            (s for s in sections if s["start_char"] <= start and s["end_char"] >= end),
            key=lambda s: (s["start_char"], -s["end_char"], s["parent_id"] is not None),
            default=None,
        )
        titles: list[str] = []
        seen = set()
        current = owner
        while current:
            if current["section_id"] in seen:
                raise ValueError("cyclic section hierarchy")
            seen.add(current["section_id"])
            titles.append(str(current["title"]))
            current = by_id.get(current["parent_id"])
        yield Segment(
            str(owner["section_id"]) if owner else "preamble",
            start,
            end,
            " > ".join(reversed(titles)),
        )


def segments(
    text: str,
    meta: dict,
    guideline: Guideline,
    *,
    context_tokens: int,
    output_tokens: int,
) -> Iterator[Segment]:
    """Reserve one token per UTF-8 byte, plus chat framing and retry margin."""
    pages = list(_PAGE.finditer(text))
    headers = list(_HEADER.finditer(text))
    for part in _parts(text):
        start = part.start
        while start < part.end:
            context = part.context
            page = next((p for p in reversed(pages) if p.end() <= start), None)
            if page:
                context += "\n" + page.group()
            header = next(
                (h for h in reversed(headers) if part.start <= h.start() < start), None
            )
            if (
                header
                and header.end() <= start
                and "\n\n" not in text[header.end() : start]
            ):
                context += "\nTable header: " + header.group()
            # OCR can turn an entire page into a heading or a table header.
            # Bound repeated context only. The original bytes are still read
            # as body text, with their exact character offsets.
            if len(context.encode()) > 1024:
                context = (
                    context.encode()[:768].decode(errors="ignore")
                    + " […] "
                    + context.encode()[-240:].decode(errors="ignore")
                )
            empty = build_extraction_prompt(
                guideline, {**meta, "section_context": context}, ""
            )
            budget = context_tokens - output_tokens - 512 - len(empty.encode())
            if budget < 128:
                raise ValueError(
                    "extraction context too small for instructions and output"
                )
            body = (
                text[start : min(start + 24000, part.end)]
                .encode()[:budget]
                .decode(errors="ignore")
            )
            end = start + len(body)
            if end < part.end:
                newline = body.rfind("\n", len(body) // 2)
                if newline >= 0:
                    end = start + newline + 1
            yield Segment(part.section_id, start, end, context)
            if end == part.end:
                break
            start = end - min(256, (end - start) // 4)


def extract_document(
    conn: sqlite3.Connection,
    doc: sqlite3.Row,
    guideline: Guideline,
    caller: Callable,
    extract: Callable,
    model_key: str,
    enabled: bool,
    context_tokens: int,
    output_tokens: int,
    check: Callable[[], None],
    staged: Callable[[], None],
) -> tuple[ExtractionResult, int]:
    text = doc["markdown"] or ""
    meta = {k: doc[k] for k in ("doc_type", "doc_date", "doc_id", "subject")}
    if not enabled:
        return extract(text, meta, guideline, caller), 0
    combined = ExtractionResult()
    rejected = 0
    for part in segments(
        text,
        meta,
        guideline,
        context_tokens=context_tokens,
        output_tokens=output_tokens,
    ):
        body = text[part.start : part.end]
        metadata = {**meta, "section_context": part.context}
        prompt = build_extraction_prompt(guideline, metadata, body)
        digest = hashlib.sha256(
            json.dumps(
                [_VERSION, model_key, guideline.content_hash, prompt],
                ensure_ascii=False,
            ).encode()
        ).hexdigest()
        key = (
            doc["doc_id"],
            doc["file_hash"] or "",
            part.section_id,
            part.start,
            part.end,
            digest,
        )
        row = conn.execute(
            "SELECT result_json FROM learn_section_state "
            "WHERE doc_id=? AND file_hash=? "
            "AND section_id=? AND start_char=? AND end_char=? AND input_hash=?",
            key,
        ).fetchone()
        if row:
            result = ExtractionResult(**json.loads(row[0]))
        else:
            # The parser's section IDs include the entire document digest.
            # Matching prompt bytes allow a moved section to reuse extraction;
            # locations are always reconstructed against the current text.
            reusable = conn.execute(
                "SELECT result_json FROM learn_section_state "
                "WHERE doc_id=? AND input_hash=? LIMIT 1",
                (doc["doc_id"], digest),
            ).fetchone()
            result = (
                ExtractionResult(**json.loads(reusable[0]))
                if reusable
                else extract(body, metadata, guideline, caller)
            )
            conn.execute("BEGIN IMMEDIATE")
            try:
                check()
                conn.execute(
                    "INSERT OR REPLACE INTO learn_section_state VALUES(?,?,?,?,?,?,?)",
                    (*key, json.dumps(asdict(result), allow_nan=False)),
                )
                staged()
                conn.commit()
            except BaseException:
                conn.rollback()
                raise
        for entity in result.entities:
            if entity not in combined.entities:
                combined.entities.append(entity)
        combined.unknown_types.extend(result.unknown_types)
        for claim in result.claims:
            quote = claim.get("evidence")
            locations = []
            if isinstance(quote, str) and quote.strip():
                index = body.find(quote)
                while index >= 0:
                    start = part.start + index
                    locations.append(
                        (part.section_id, start, start + len(quote), quote)
                    )
                    index = body.find(quote, index + 1)
            if locations:
                combined.claims.append({**claim, "locations": locations})
            else:
                rejected += 1
    return combined, rejected
