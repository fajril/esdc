"""Letter-number citation extraction for Indonesian correspondence.

Documents in this corpus cite each other by nomor surat in body text
("menindaklanjuti surat No. SRT-0184/SKKO0000/2016/S1"). Extracting
those deterministically gives a citation graph with no LLM and no
hallucination surface.

Normalization strips ALL whitespace rather than collapsing runs: real
doc_number values carry erratic internal spacing ('SRT- 0204
/SKKIE1000/2025/S1'), so pod_matcher._norm — which only collapses runs —
compares two spellings of one letter as different strings.
"""

from __future__ import annotations

import re
from collections import defaultdict

# A nomor surat is: an optional dash-terminated series prefix (SRT-, T-),
# a 2-5 digit sequence, then two or three slash-separated segments.
# The (?<![A-Z0-9]) guard stops an Indonesian word preceding a bare number
# ("surat 0433 /...") from being absorbed as the series prefix. Segments
# allow dots because ministry numbers use them (T-37/MG.04/MEM.M/2025), but
# must END on an alphanumeric — otherwise a citation closing a sentence
# ("... T-37/MG.04/MEM.M/2025.") swallows the full stop.
_NUMBER = (
    r"\d{2,5}\s*/\s*[A-Z0-9.]{1,19}[A-Z0-9]"
    r"\s*/\s*[A-Z0-9.-]{0,19}[A-Z0-9](?:\s*/\s*[A-Z0-9.-]{0,9}[A-Z0-9])?"
)
LETTER_NUM_RE = re.compile(r"(?<![A-Z0-9])(?:[A-Z]{1,6}-\s*)?" + _NUMBER, re.I)
# OCR can split a serial, drop a separator or omit the serial altogether.
# Require an office code, year and suffix for these explicit lookups.
# Keep the stricter grammar above when inferring references in body text.
_SERIES = r"(?:[A-Z]{1,6}\s*[-–]\s*)?"
_YEAR_SUFFIX = r"\s*/\s*(?:19|20)\d{2}\s*[-/]\s*[A-Z]\d+\b"
LETTER_QUERY_RE = re.compile(
    rf"(?<![A-Z0-9]){_SERIES}{_NUMBER}|"
    rf"(?<![\w./-]){_SERIES}(?:"
    r"(?:(?:(?=[A-Z0-9]{0,4}\d)[A-Z0-9]{2,5}(?:/\d)?\s*)?/\s*|\d{2,5}\s*-\s*)"
    r"[A-Z]{1,10}\d{2,10}|\d{2,5}\s+[A-Z]{4,16}"
    rf"){_YEAR_SUFFIX}",
    re.I,
)


def normalize_letter_number(value: str | None) -> str:
    """Canonical form of a letter number: no whitespace, uppercased."""
    if not value:
        return ""
    return re.sub(r"\s+", "", str(value)).upper()


def extract_letter_numbers(markdown: str, *, query: bool = False) -> list[str]:
    """Normalized letter numbers cited in body text, deduped, in order."""
    if not markdown:
        return []
    seen: set[str] = set()
    out: list[str] = []
    pattern = LETTER_QUERY_RE if query else LETTER_NUM_RE
    for raw in pattern.findall(markdown):
        if query and not re.search("[a-z]", raw, re.I):
            continue  # A date such as 12/12/2025 is not an explicit lookup.
        norm = normalize_letter_number(raw)
        if norm and norm not in seen:
            seen.add(norm)
            out.append(norm)
    return out


def metadata_number(query: str) -> str:
    """Try a literal, possibly irregular OCR number only against stored metadata.

    A missing series, a misread digit or a different separator must not widen
    the citation grammar used to infer references in document bodies.
    """
    if len(query) > 160:
        return ""
    value = re.sub(
        r"^(?:(?:cari|find)\s+)?(?:(?:surat|letter)\s+)?(?:(?:no\.?|nomor|number)\s+)?",
        "",
        query.strip(),
        flags=re.I,
    ).rstrip("?.")
    # Some OCR records put a calendar date in doc_number. Even an exact
    # match on that field cannot turn a date or ratio into a letter number.
    if "/" in value and re.search(r"\d", value) and re.search("[a-z]", value, re.I):
        return normalize_letter_number(value)
    return ""


def mask_letter_numbers(query: str) -> str:
    """Exclude letter years and level-like suffixes from intent classification."""

    def replace(match: re.Match[str]) -> str:
        # Keep numeric dates and ratios as written.
        return "surat" if re.search("[a-z]", match[0], re.I) else match[0]

    return LETTER_QUERY_RE.sub(replace, query)


def resolve_letter_numbers(numbers, documents):
    """Resolve only unique canonical identities among the authorized documents.

    ``documents`` supplies (doc_id, doc_number) rows already scoped by caller.
    A reference identifies correspondence, never its revision direction.
    """
    lookup = defaultdict(set)
    for doc_id, number in documents:
        if key := normalize_letter_number(number):
            lookup[key].add(doc_id)
    results = []
    for key in dict.fromkeys(map(normalize_letter_number, numbers)):
        candidates = sorted(lookup.get(key, ()))
        status = (
            "success"
            if len(candidates) == 1
            else "ambiguous"
            if candidates
            else "no_results"
        )
        results.append(
            {
                "number": key,
                "status": status,
                "candidates": candidates,
                "doc_id": candidates[0] if len(candidates) == 1 else None,
            }
        )
    return results


def cited_documents(conn, doc_id: str, *, offset=0, limit=10):
    """One hop, in mention order, on an already access-scoped connection."""
    from .document_index import snapshot

    if (
        type(offset) is not int
        or offset < 0
        or type(limit) is not int
        or not 1 <= limit <= 100
    ):
        raise ValueError("Invalid citation page")
    with snapshot(conn):
        source = conn.execute(
            "SELECT markdown,doc_number,doc_date FROM documents WHERE doc_id=?",
            (doc_id,),
        ).fetchone()
        if not source:
            return {
                "status": "no_results",
                "results": [],
                "truncated": False,
                "next_offset": None,
            }
        numbers = [
            n
            for n in extract_letter_numbers(source[0])
            if n != normalize_letter_number(source[1])
        ]
        rows = conn.execute(
            "SELECT doc_id,doc_number,doc_date FROM documents "
            "WHERE doc_number IS NOT NULL"
        ).fetchall()
    dates = {r[0]: r[2] for r in rows}
    results = resolve_letter_numbers(
        numbers[offset : offset + limit], ((r[0], r[1]) for r in rows)
    )
    for item in results:
        target = dates.get(item["doc_id"])
        if target and source[2] and target > source[2]:
            item["warnings"] = ["Referenced letter is dated later; verify chronology."]
    more = offset + limit < len(numbers)
    return {
        "status": "success" if results else "no_results",
        "results": results,
        "truncated": more,
        "next_offset": offset + limit if more else None,
    }
