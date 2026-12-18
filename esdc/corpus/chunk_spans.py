"""Lossless translation between legacy embedding text and source Markdown."""

from bisect import bisect_right

from .chunker import PAGE_MARKER_RE, chunk_markdown
from .document_index import Document, current, load, snapshot


def map_chunk_spans(doc: Document, chunks) -> list[dict]:
    """Translate cleaned offsets with cumulative marker lengths, including overlap."""
    cuts = [0]
    removed = [0]
    for marker in PAGE_MARKER_RE.finditer(doc.markdown):
        cuts.append(marker.start() - removed[-1])
        removed.append(removed[-1] + marker.end() - marker.start())
    spans = []
    for chunk in chunks:
        if chunk.clean_start is None or not doc.sections:
            continue  # No positional evidence for caller-supplied arbitrary chunks.
        pos = chunk.clean_start
        end = pos + len(chunk.text)
        ordinal = 0
        while pos < end:
            i = bisect_right(cuts, pos)
            stop = min(end, cuts[i]) if i < len(cuts) else end
            delta = removed[i - 1]
            if pos < 0 or stop + delta > len(doc.markdown):
                raise ValueError("Chunk outside document")
            for ref in doc.segments(pos + delta, stop + delta):
                a, b = ref["start_char"], ref["end_char"]
                x, y = a - delta - chunk.clean_start, b - delta - chunk.clean_start
                if chunk.text[x:y] != doc.markdown[a:b]:
                    raise ValueError("Chunk does not reproduce source")
                spans.append(
                    dict(
                        chunk_id=f"{doc.doc_id}:{chunk.index:04d}",
                        ordinal=ordinal,
                        chunk_start=x,
                        chunk_end=y,
                        **ref,
                    )
                )
                ordinal += 1
            pos = stop
    return spans


_COLUMNS = """chunk_id VARCHAR, ordinal INTEGER, chunk_start INTEGER, chunk_end INTEGER,
    doc_id VARCHAR, markdown_sha256 VARCHAR, generation VARCHAR, section_id VARCHAR,
    start_char INTEGER, end_char INTEGER, start_page INTEGER, end_page INTEGER,
    method VARCHAR, quote_sha256 VARCHAR"""
_NAMES = [field.split()[0] for field in _COLUMNS.split(",")]


def ensure(conn, *, staged=False):
    table = "document_chunk_spans_reembed" if staged else "document_chunk_spans"
    conn.execute(
        f"CREATE TABLE IF NOT EXISTS {table} "
        f"({_COLUMNS}, PRIMARY KEY(chunk_id,ordinal))"
    )
    return table


def replace(conn, doc, chunks, *, staged=False):
    table = ensure(conn, staged=staged)
    spans = map_chunk_spans(doc, chunks)
    conn.execute(f"DELETE FROM {table} WHERE doc_id=?", [doc.doc_id])
    if spans:
        conn.executemany(
            f"INSERT INTO {table} VALUES ({','.join('?' for _ in _NAMES)})",
            [[s[k] for k in _NAMES] for s in spans],
        )
    return len(spans)


def _replay(conn, doc, chunk_size, overlap):
    chunks = chunk_markdown(doc.markdown, chunk_size, overlap)
    stored = conn.execute(
        """SELECT chunk_id,chunk_index,section,chunk_text FROM document_chunks
        WHERE doc_id=? ORDER BY chunk_index""",
        [doc.doc_id],
    ).fetchall()
    if stored == [
        (f"{doc.doc_id}:{c.index:04d}", c.index, c.section, c.text) for c in chunks
    ]:
        return chunks
    return None


def backfill_chunk_spans(conn, sqlite_conn, *, chunk_size, overlap, dry_run=True):
    """Replay the exact configured chunker, never infer a position from text.

    The caller owns the DuckDB transaction. Unreproducible documents are
    deliberately left without locations until their chunks are rebuilt.
    """
    report = {"mapped": 0, "unmapped": [], "spans": 0}
    if not dry_run:
        ensure(conn)
        conn.execute("DELETE FROM document_chunk_spans")
    ids = conn.execute(
        "SELECT DISTINCT doc_id FROM document_chunks ORDER BY doc_id"
    ).fetchall()
    with snapshot(sqlite_conn):
        for (doc_id,) in ids:
            doc = load(sqlite_conn, doc_id)
            if not doc or current(sqlite_conn, doc) is False:
                report["unmapped"].append(doc_id)
                continue
            chunks = _replay(conn, doc, chunk_size, overlap)
            if chunks is None:
                report["unmapped"].append(doc_id)
                continue
            report["mapped"] += len(chunks)
            report["spans"] += (
                len(map_chunk_spans(doc, chunks))
                if dry_run
                else replace(conn, doc, chunks)
            )
    return report


def attach_sources(conn, sqlite_conn, hits, cfg):
    """Verify generation and complete reconstruction before serving a location."""
    by_chunk = {hit["chunk_id"]: hit for hit in hits if "chunk_id" in hit}
    if not by_chunk:
        return
    rows = []
    if conn.execute(
        "SELECT 1 FROM information_schema.tables "
        "WHERE table_name='document_chunk_spans'"
    ).fetchone():
        rows = conn.execute(
            "SELECT * FROM document_chunk_spans WHERE chunk_id IN (SELECT unnest(?)) "
            "ORDER BY chunk_id,ordinal",
            [list(by_chunk)],
        ).fetchall()
    documents = {}
    with snapshot(sqlite_conn):
        # Read-only deployments can serve old chunks before the physical backfill.
        # A replay must match *all* chunks, not just the returned passage.
        missing = by_chunk.keys() - {row[0] for row in rows}
        for doc_id in {by_chunk[key]["doc_id"] for key in missing}:
            doc = load(sqlite_conn, doc_id)
            if not doc:
                continue
            if current(sqlite_conn, doc) is False:
                raise StaleChunkError
            documents[doc_id] = doc
            if "chunk_size" not in cfg or "chunk_overlap" not in cfg:
                continue
            chunks = _replay(conn, doc, cfg["chunk_size"], cfg["chunk_overlap"])
            if chunks:
                rows.extend(
                    tuple(s[k] for k in _NAMES)
                    for s in map_chunk_spans(doc, chunks)
                    if s["chunk_id"] in missing
                )
        for row in rows:
            chunk_id, _, x, y, doc_id = row[:5]
            hit = by_chunk[chunk_id]
            if doc_id not in documents:
                doc = load(sqlite_conn, doc_id)
                documents[doc_id] = (
                    doc if doc and current(sqlite_conn, doc) is not False else None
                )
            doc = documents[doc_id]
            ref = dict(zip(_NAMES[4:], row[4:], strict=True))
            a, b = ref["start_char"], ref["end_char"]
            refs = hit.setdefault("sources", [])
            if (
                not doc
                or doc_id != hit["doc_id"]
                or not 0 <= a < b <= len(doc.markdown)
                or x != (refs[-1]["chunk_end"] if refs else 0)
                or hit["chunk_text"][x:y] != doc.markdown[a:b]
                or ref != next(doc.segments(a, b))
            ):
                raise StaleChunkError
            refs.append(dict(**ref, chunk_start=x, chunk_end=y))
    for hit in hits:
        if hit.get("sources") and hit["sources"][-1]["chunk_end"] != len(
            hit["chunk_text"]
        ):
            raise StaleChunkError


class StaleChunkError(ValueError):
    """A projected hit belongs to an older or inconsistent document."""
