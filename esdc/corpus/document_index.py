"""Versioned locations in the original, unmodified Unicode Markdown."""

import hashlib
import json
import re
import sqlite3
from bisect import bisect_right
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

from .chunker import PAGE_MARKER_RE

PARSER_VERSION = 1
_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})")
_HEADING = re.compile(r" {0,3}(#{1,6})[ \t]+(.+)")
_LABEL = re.compile(
    r"(?:lampiran(?:\s+[\dIVX]+)?|daftar isi|appendix(?:\s+\w+)?|bab\s+[\dIVX]+)"
    r"(?:\s*[:.–-]\s*.+)?",
    re.I,
)
_MARKER = re.compile(
    r"<!--\s*page\s+(\d{1,6})(?:\s+image\s+(\d{1,6}))?:\s*(native|llm_ocr|ocr)\s*-->"
)


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def parse_sections(markdown: str) -> list[dict]:
    """Preorder, with inclusive descendants and end-exclusive source offsets."""
    headings = []
    title_starts = {}
    # A page marker followed immediately by a heading belongs to that heading.
    marker_start = None
    page_prefixes = {}
    fence = ""
    pos = 0
    for raw in markdown.splitlines(keepends=True):
        line = raw.rstrip()
        start, pos = pos, pos + len(raw)
        if not fence and _MARKER.fullmatch(line.strip()):
            marker_start = start
            continue
        if marker_start is not None and line:
            page_prefixes[start] = marker_start
            marker_start = None
        if fence:
            if line.lstrip().startswith(fence) and not line.strip().strip(fence[0]):
                fence = ""
        elif match := _FENCE.match(line):
            fence = match[1]
        elif match := _HEADING.fullmatch(line):
            headings.append((start, len(match[1]), match[2].strip()))
            title_starts[start] = start + match.start(2)
        elif _LABEL.fullmatch(line.strip()):
            headings.append((start, 1, line.strip()))
            title_starts[start] = start + len(line) - len(line.lstrip())
    if not headings:
        headings.append((0, 1, "Document"))
    elif PAGE_MARKER_RE.sub("", markdown[: headings[0][0]]).strip():
        headings.insert(0, (0, 1, "Pembuka"))
    sections: list[dict] = []
    stack: list[tuple[int, dict]] = []
    version = digest(markdown)[:16]
    for i, (start, level, title) in enumerate(headings):
        heading_char = start
        start = page_prefixes.get(start, start)
        while stack and stack[-1][0] >= level:
            stack.pop()[1]["end_char"] = start
        section = {
            "section_id": f"s{PARSER_VERSION}-{version}-{i + 1}",
            "title": title,
            "parent_id": stack[-1][1]["section_id"] if stack else None,
            "depth": len(stack) + 1,
            "ordinal": i,
            "start_char": start if i else 0,
            "end_char": len(markdown),
            "title_char": title_starts.get(heading_char),
        }
        sections.append(section)
        stack.append((level, section))
    return sections if markdown.strip() else []


def _pages(text, file_name, expected, method):
    suffix = Path(file_name or "").suffix.lower()
    if (
        suffix
        and suffix != ".pdf"
        or method in {"docx", "markdown", "native_docx", "native_md"}
    ):
        return [], []
    pages = []
    warnings = []
    current = None
    for m in re.finditer(r"(?im)^[ \t]*<!--\s*page\b[^\r\n]*", text):
        # Some extractions start the page body on the same line as the
        # closed marker. Preserve that text and its original offsets.
        marker = _MARKER.match(m[0].lstrip())
        if not marker or m[0].count("<!--") != 1:
            return [], ["Malformed page marker; physical locations unavailable."]
        number, image, origin = marker.groups()
        if image:
            if (
                not current
                or int(number) != current["page_number"]
                or int(image) != len(current["images"]) + 1
            ):
                return [], ["Invalid image sequence; physical locations unavailable."]
            current["images"].append(
                {"start_char": m.start(), "method": origin, "image": int(image)}
            )
            continue
        if int(number) != len(pages) + 1 or (not current and text[: m.start()].strip()):
            return [], ["Invalid page sequence; physical locations unavailable."]
        if current:
            current["end_char"] = m.start()
        current = {
            "page_number": int(number),
            "start_char": m.start(),
            "end_char": len(text),
            "method": origin,
            "images": [],
        }
        pages.append(current)
    if expected and len(pages) != expected or suffix == ".pdf" and not pages:
        warnings.append("Incomplete page markers; physical locations unavailable.")
        pages = []
    for page in pages:
        for image in page["images"]:
            image["end_char"] = page["end_char"]
        for prev, nxt in zip(page["images"], page["images"][1:], strict=False):
            prev["end_char"] = nxt["start_char"]
    return pages, warnings


@dataclass
class Document:
    doc_id: str
    file_hash: str
    markdown: str
    file_name: str = ""
    page_count: int | None = None
    extraction_method: str = "unknown"

    def __post_init__(self):
        """Build a complete location partition before any projection is written."""
        self.sha = digest(self.markdown)
        self.generation = digest(
            json.dumps(
                [
                    PARSER_VERSION,
                    self.doc_id,
                    self.file_hash,
                    self.sha,
                    self.file_name,
                    self.page_count,
                    self.extraction_method,
                ]
            )
        )
        self.pages, self.warnings = _pages(
            self.markdown, self.file_name, self.page_count, self.extraction_method
        )
        self.sections = parse_sections(self.markdown)
        self.by_id = {s["section_id"]: s for s in self.sections}
        self.starts = [s["start_char"] for s in self.sections]
        locations = {0: (None, self.extraction_method)}
        for page in self.pages:
            for block in [page, *page["images"]]:
                locations[block["start_char"]] = (page["page_number"], block["method"])
        self.blocks = sorted(locations)
        self.origins = locations
        self.boundaries = sorted(set(self.blocks + self.starts + [len(self.markdown)]))
        for s in self.sections:
            a, b = s["start_char"], s["end_char"]
            parent = self.by_id.get(s["parent_id"])
            if (
                not 0 <= a < b <= len(self.markdown)
                or parent
                and not (parent["start_char"] < a and b <= parent["end_char"])
            ):
                raise ValueError("Invalid section containment")
            s["start_page"] = self.origin(a)[0]
            s["end_page"] = self.origin(b - 1)[0]

    def origin(self, pos):
        return self.origins[self.blocks[bisect_right(self.blocks, pos) - 1]]

    def segments(self, start, end):
        """Split at every heading, page or OCR transition, without duplicates."""
        while start < end:
            stop = min(end, self.boundaries[bisect_right(self.boundaries, start)])
            section = self.sections[bisect_right(self.starts, start) - 1]
            page, method = self.origin(start)
            yield {
                "doc_id": self.doc_id,
                "markdown_sha256": self.sha,
                "generation": self.generation,
                "section_id": section["section_id"],
                "start_char": start,
                "end_char": stop,
                "start_page": page,
                "end_page": page,
                "method": method,
                "quote_sha256": digest(self.markdown[start:stop]),
            }
            start = stop


@contextmanager
def snapshot(conn):
    """Nest safely inside caller transactions, including read-only snapshots."""
    conn.execute("SAVEPOINT corpus_locations")
    try:
        yield
    except BaseException:
        conn.execute("ROLLBACK TO corpus_locations")
        raise
    finally:
        conn.execute("RELEASE corpus_locations")


def load(conn, doc_id):
    columns = {r[1] for r in conn.execute("PRAGMA table_info(documents)")}
    if not columns:
        return None
    fields = [
        k if k in columns else default
        for k, default in (
            ("file_hash", "''"),
            ("markdown", "''"),
            ("file_name", "''"),
            ("page_count", "NULL"),
            ("extraction_method", "'unknown'"),
        )
    ]
    row = conn.execute(
        f"SELECT {','.join(fields)} FROM documents WHERE doc_id=?", (doc_id,)
    ).fetchone()
    return Document(doc_id, *row) if row else None


def ensure_index(conn):
    conn.execute("""CREATE TABLE IF NOT EXISTS document_index (
        doc_id TEXT PRIMARY KEY REFERENCES documents(doc_id) ON DELETE CASCADE,
        file_hash TEXT, markdown_sha256 TEXT NOT NULL, parser_version INTEGER,
        generation TEXT NOT NULL, status TEXT, page_count INTEGER,
        section_count INTEGER, error TEXT,
        published_at TEXT DEFAULT CURRENT_TIMESTAMP)""")
    conn.execute("""CREATE TABLE IF NOT EXISTS document_pages (
        doc_id TEXT REFERENCES document_index(doc_id) ON DELETE CASCADE,
        generation TEXT, page_number INTEGER, start_char INTEGER, end_char INTEGER,
        method TEXT,
        images_json TEXT, sha256 TEXT, PRIMARY KEY(doc_id,page_number))""")
    conn.execute("""CREATE TABLE IF NOT EXISTS document_sections (
        doc_id TEXT REFERENCES document_index(doc_id) ON DELETE CASCADE,
        generation TEXT,
        section_id TEXT, parent_id TEXT, ordinal INTEGER, depth INTEGER, title TEXT,
        start_char INTEGER, end_char INTEGER, start_page INTEGER, end_page INTEGER,
        sha256 TEXT, PRIMARY KEY(doc_id,section_id))""")
    # Some importers open SQLite without enabling foreign keys.
    conn.execute("""CREATE TRIGGER IF NOT EXISTS document_index_delete
        AFTER DELETE ON documents
        BEGIN
          DELETE FROM document_sections WHERE doc_id=OLD.doc_id;
          DELETE FROM document_pages WHERE doc_id=OLD.doc_id;
          DELETE FROM document_index WHERE doc_id=OLD.doc_id;
        END""")


def _records(doc):
    for items, fields in [
        (doc.pages, "page_number start_char end_char method images"),
        (
            doc.sections,
            "section_id parent_id ordinal depth title start_char end_char "
            "start_page end_page",
        ),
    ]:
        yield [
            (
                doc.doc_id,
                doc.generation,
                *(
                    json.dumps(item[k]) if k == "images" else item[k]
                    for k in fields.split()
                ),
                digest(doc.markdown[item["start_char"] : item["end_char"]]),
            )
            for item in items
        ]


def current(conn, doc):
    if not conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name='document_index'"
    ).fetchone():
        return None
    row = conn.execute(
        "SELECT generation,markdown_sha256,parser_version,page_count,section_count,"
        "file_hash,status FROM document_index WHERE doc_id=?",
        (doc.doc_id,),
    ).fetchone()
    if row is None:
        return None
    if tuple(row) != (
        doc.generation,
        doc.sha,
        PARSER_VERSION,
        len(doc.pages),
        len(doc.sections),
        doc.file_hash,
        "partial" if doc.warnings else "ready",
    ):
        return False
    for records, table, order in zip(
        _records(doc),
        ("document_pages", "document_sections"),
        ("page_number", "ordinal"),
        strict=True,
    ):
        rows = conn.execute(
            f"SELECT * FROM {table} WHERE doc_id=? ORDER BY {order}", (doc.doc_id,)
        )
        if [tuple(r) for r in rows] != records:
            return False
    return True


def publish(conn, doc):
    """Caller owns the transaction containing both document and derived rows."""
    ensure_index(conn)
    for table in ("document_pages", "document_sections", "document_index"):
        conn.execute(f"DELETE FROM {table} WHERE doc_id=?", (doc.doc_id,))
    conn.execute(
        """INSERT INTO document_index
        (doc_id,file_hash,markdown_sha256,parser_version,generation,status,page_count,section_count,error)
        VALUES (?,?,?,?,?,?,?,?,?)""",
        (
            doc.doc_id,
            doc.file_hash,
            doc.sha,
            PARSER_VERSION,
            doc.generation,
            "partial" if doc.warnings else "ready",
            len(doc.pages),
            len(doc.sections),
            "; ".join(doc.warnings) or None,
        ),
    )
    pages, sections = _records(doc)
    conn.executemany("INSERT INTO document_pages VALUES (?,?,?,?,?,?,?,?)", pages)
    conn.executemany(
        "INSERT INTO document_sections VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", sections
    )
    if not current(conn, doc):
        raise ValueError("Document index verification failed")


def backfill_document_index(
    conn: sqlite3.Connection, *, dry_run=True, limit=None
) -> dict:
    """Preview without DDL; limit counts pending documents, so batches resume.

    An outermost SAVEPOINT commits at RELEASE, including when the caller
    immediately closes its writer. Nested work stays in its caller's transaction.
    """
    if limit is not None and (type(limit) is not int or limit < 0):
        raise ValueError("limit must be a non-negative integer")
    report = {
        "dry_run": dry_run,
        "scanned": 0,
        "pending": 0,
        "indexed": 0,
        "skipped": 0,
        "partial": 0,
        "failed": 0,
        "errors": {},
    }
    if not dry_run:
        with snapshot(conn):
            ensure_index(conn)
    ids = conn.execute("SELECT doc_id FROM documents ORDER BY doc_id").fetchall()
    for (doc_id,) in ids:
        if limit is not None and report["pending"] >= limit:
            break
        report["scanned"] += 1
        try:
            with snapshot(conn):
                doc = load(conn, doc_id)
                if not doc:
                    raise ValueError("Document removed")
                if current(conn, doc):
                    report["skipped"] += 1
                    continue
                report["pending"] += 1
                report["partial"] += bool(doc.warnings)
                if not dry_run:
                    publish(conn, doc)
            report["indexed"] += int(not dry_run)
        except (ValueError, sqlite3.Error) as exc:
            report["failed"] += 1
            report["errors"][doc_id] = type(exc).__name__
    return report
