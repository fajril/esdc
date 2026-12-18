"""Read approved offline PDF selections. No SDK, model, or network fallback.

An export maps (SHA-256 of question, doc_id) to the selected tree nodes.
The page slices must be independently extracted from the pinned original PDF.
Markdown line numbers and generated summaries are never treated as evidence.
"""

import hashlib

from esdc.corpus.evaluate import reconstruct

REVISION = "75804be856f44098d955f677d2b6ac83e8a5a4dd"


class PageIndexReplay:
    def __init__(self, selections, approved_pdfs, *, model, max_tokens, max_calls):
        if not model or min(max_tokens, max_calls) < 1:
            raise ValueError("pin model and budgets")
        self.selections = selections
        self.approved_pdfs = approved_pdfs
        self.model = model
        self.max_tokens = max_tokens
        self.max_calls = max_calls

    def __call__(self, query: str, doc_id: str) -> dict:
        if doc_id not in self.approved_pdfs:
            raise PermissionError("unapproved PDF")
        digest, pages = self.approved_pdfs[doc_id]
        key = hashlib.sha256(query.encode()).hexdigest(), doc_id
        row = self.selections[key]
        if (
            row["revision"] != REVISION
            or row["version"] != "0.8.13"
            or row["model"] != self.model
            or row["pdf_sha256"] != digest
            or not 0 <= row["calls"] <= self.max_calls
            or not 0 <= row["tokens"] <= self.max_tokens
        ):
            raise ValueError("unverified export or exceeded budget")
        sources = []
        for node in row["nodes"]:
            ref = {
                "doc_id": doc_id,
                "section_id": node["node_id"],
                "start_page": node["start_index"],
                "end_page": node["end_index"],
                "start_char": node["start_char"],
                "end_char": node["end_char"],
                "quote": node["quote"],
            }
            if not ref["section_id"] or not reconstruct(ref, pages):
                raise ValueError("unverified PDF location")
            sources.append(ref)
        return {
            "status": "success" if sources else "no_results",
            "text": "\n".join(s["quote"] for s in sources),
            "sources": sources,
        }
