"""Only replay independently verified, versioned PDF selections."""

import hashlib
from unittest.mock import Mock

import pytest

from esdc.corpus.evaluate import paired_eval
from tests.eval.pageindex_replay import REVISION, PageIndexReplay


def test_pdf_replay_requires_verified_scope_version_budget_and_physical_page():
    sha = hashlib.sha256(b"synthetic pdf").hexdigest()
    pages = ["header", "body"]
    key = hashlib.sha256(b"q").hexdigest(), "doc"
    selection = {
        "version": "0.8.13",
        "revision": REVISION,
        "model": "offline-v1",
        "pdf_sha256": sha,
        "calls": 1,
        "tokens": 42,
        "nodes": [
            {
                "node_id": "branch",
                "start_index": 2,
                "end_index": 2,
                "start_char": 6,
                "end_char": 10,
                "quote": "body",
            }
        ],
    }
    replay = PageIndexReplay(
        {key: selection},
        {"doc": (sha, pages)},
        model="offline-v1",
        max_tokens=50,
        max_calls=1,
    )
    store = Mock()
    store.search.return_value = {"status": "success", "results": [{"doc_id": "doc"}]}
    row = {"id": "case", "query": "q", "expected": ["doc"], "required_facts": ["body"]}
    report = paired_eval(
        [row],
        store,
        lambda q, hits: hits[0].get("navigation", {"text": ""}),
        lambda q, d: {"text": ""},
        {"doc": pages},
        pageindex=replay,
    )
    assert report["C"] == "replay"
    assert report["locked"]["C"].outcomes == {"case": True}
    assert report["full"]["C"].outcomes == {"case": True}
    assert store.search.call_count == 4
    with pytest.raises(PermissionError):
        replay("q", "unknown")
    for field, bad in (
        ("revision", "older"),
        ("pdf_sha256", "other"),
        ("calls", 2),
        ("tokens", 51),
        ("model", "other"),
    ):
        previous = selection[field]
        selection[field] = bad
        with pytest.raises(ValueError):
            replay("q", "doc")
        selection[field] = previous
    selection["nodes"][0]["start_index"] = 1
    with pytest.raises(ValueError, match="location"):
        replay("q", "doc")
