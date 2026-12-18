"""Offline adapter for approved PageIndex OSS PDF selections.

Accept only physical ranges and a pinned run manifest. No SDK, model, endpoint
or Markdown line-number conversion is involved. The answer receives only text
reconstructed by the local source reader.
"""

from .document_index import digest, load, snapshot
from .navigation import read_document_pages

VERSION = "0.8.13"
REVISION = "75804be856f44098d955f677d2b6ac83e8a5a4dd"


def pageindex_replay(
    conn, records, *, model, token_limit, call_limit, access_scope="", max_chars=10_000
):
    """Return a (query, doc_id) callback for paired evaluation on approved PDFs."""
    if not model or min(token_limit, call_limit, max_chars) < 1:
        raise ValueError("Missing PageIndex replay limits")
    selections = {}
    for row in records:
        if (
            row["version"] != VERSION
            or row["revision"] != REVISION
            or row["model"] != model
            or row["approved"] is not True
            or not 0 <= row["tokens"] <= token_limit
            or not 0 <= row["calls"] <= call_limit
            or not 1 <= row["start_page"] <= row["end_page"]
            or row["end_page"] - row["start_page"] >= 20
        ):
            raise ValueError("Unapproved or out-of-budget PageIndex replay")
        key = row["query_sha256"], row["doc_id"]
        if key in selections:
            raise ValueError("Ambiguous PageIndex selection")
        selections[key] = dict(row)

    def navigate(query, doc_id):
        selection = selections.get((digest(query), doc_id))
        if selection is None:
            raise ValueError("Missing replay for this document and query")
        with snapshot(conn):
            doc = load(conn, doc_id)
            if (
                not doc
                or not doc.file_name.lower().endswith(".pdf")
                or doc.file_hash != selection["file_hash"]
                or doc.sha != selection["markdown_sha256"]
            ):
                raise ValueError("Unverified replay source")
            return read_document_pages(
                conn,
                doc_id,
                start_page=selection["start_page"],
                end_page=selection["end_page"],
                max_chars=max_chars,
                access_scope=access_scope,
            )

    return navigate
