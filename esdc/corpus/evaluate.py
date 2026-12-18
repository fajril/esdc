"""Retrieval and evidence evaluation over JSONL query sets.

Line format: {"query": "...", "expected": ["<doc_id or file_name>", ...]}
A query passes at k when any of the top-k results matches an expected
doc_id or file_name. Optional final-answer labels are scored separately.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
import time
from collections.abc import Callable, Mapping
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from esdc.corpus.pipeline import _progress_with_status


class SearchHits(list[dict]):
    """Ranked results for answer callbacks, including empty lookup outcomes."""

    def __init__(self, response: dict, limit: int):
        self.status = response.get("status")
        if self.status not in {"success", "no_results", "ambiguous"}:
            raise ValueError("retrieval failed")
        # An ambiguous lookup supplies no verified document for navigation.
        hits = response["results"] if self.status == "success" else []
        super().__init__(hits[:limit])


@dataclass
class ClassReport:
    n_queries: int = 0
    pass_at: dict[int, float] = field(default_factory=dict)
    recall_at: dict[int, float] = field(default_factory=dict)
    abstention: float | None = None
    n_positive: int = 0
    n_sources: int = 0
    matched_sources: dict[int, int] = field(default_factory=dict)
    complete_at: dict[int, float] = field(default_factory=dict)

    def add(
        self, cls: str, expected: set[str], results: list[dict], ks: tuple[int, ...]
    ):
        """Macro recall uses queries; matched_sources counts distinct sources."""
        self.n_queries += 1
        if cls == NEGATIVE_CLASS:
            return
        if not expected:
            if cls in RECALL_CLASSES:
                for k in ks:
                    self.recall_at.setdefault(k, 0.0)
            return
        self.n_positive += 1
        self.n_sources += len(expected)
        for k in ks:
            found = {r.get(key) for r in results[:k] for key in ("doc_id", "file_name")}
            n = len(expected & found)
            self.matched_sources[k] = self.matched_sources.get(k, 0) + n
            for rates, value in (
                (self.pass_at, bool(n)),
                (self.complete_at, n == len(expected)),
                (self.recall_at, n / len(expected)),
            ):
                if rates is self.recall_at and cls not in RECALL_CLASSES and k < 5:
                    continue
                rates[k] = (
                    rates.get(k, 0) * (self.n_positive - 1) + value
                ) / self.n_positive


@dataclass
class EvalReport:
    n_queries: int = 0
    pass_at: dict[int, float] = field(default_factory=dict)
    mean_latency_ms: float = 0.0
    failures: list[str] = field(default_factory=list)
    by_class: dict[str, ClassReport] = field(default_factory=dict)
    n_positive: int = 0
    n_attempted: int = 0
    p50_ms: float | None = None
    p95_ms: float | None = None
    answers: dict[str, AnswerReport] = field(default_factory=dict)


def percentile(samples: list[float], fraction: float) -> float | None:
    """Nearest rank, including the maximum for small p95 samples."""
    return sorted(samples)[math.ceil(len(samples) * fraction) - 1] if samples else None


# Classes whose `expected` names several documents. Pass@k treats
# retrieving one of four the same as retrieving all four, so these are
# scored by Recall@k as well.
RECALL_CLASSES = frozenset({"cross_reference", "thematic"})

# A negative query has expected == [] — nothing in the corpus answers it.
# search() always returns something, so scoring this class means detecting
# that nothing relevant came back.
#
# Retrieval alone cannot score abstention. The original design thresholded
# the reranker's P("yes"), the only calibrated score in the pipeline. Measured
# 2026-08-06 over 19 negatives (queries about Norwegian fields, which cannot
# exist in an Indonesian upstream corpus) against 12 answerable lookups:
#
#     negatives  min 0.0389  max 0.9999  mean 0.9363   (16 of 19 above 0.97)
#     positives  min 0.9968  max 1.0000  mean 0.9995
#
# max(negative) exceeds min(positive), so NO threshold separates them. The
# reranker scores template match, not entity identity: "persetujuan POFD
# Lapangan Volve" against "Persetujuan POFD Lapangan Securai" scores 0.9999
# because both are POFD approval letters — the field name, which carries the
# entire discriminative burden, does not move the score. See the reranker
# module docstring.
#
# Do not reintroduce a floor. Detecting absence needs a signal the reranker
# does not carry — e.g. requiring an entity mentioned in the query to match a
# retrieved document's field_name/wk_name/subject.
NEGATIVE_CLASS = "negative"


def row_class(row: dict[str, Any]) -> str:
    """Query class for a row.

    Rows predating classes score in their own bucket rather than being
    folded into `lookup`: they were synthesized from the document's own
    subject line, which the context prefix stamps onto every chunk, so
    they are systematically easier and must never be averaged with
    leak-free queries.
    """
    return str(row.get("class") or "lookup_legacy")


def run_eval(
    queries_path: Path,
    ks: tuple[int, ...] = (1, 5, 10),
    rerank: bool | None = None,
    store: Any | None = None,
    *,
    answer: Callable[[str, list[dict]], dict] | None = None,
    documents: Mapping[str, list[str]] | None = None,
    locked_sha256: str | None = None,
    split: str = "test",
) -> EvalReport:
    """Score legacy JSONL, or a single digest-verified family partition."""
    report = EvalReport()
    if not ks or min(ks) < 1:
        raise ValueError("positive k required")
    ks = tuple(dict.fromkeys(ks))
    if locked_sha256 is not None:
        from esdc.corpus.query_gen import read_locked_cases

        cases = read_locked_cases(Path(queries_path), locked_sha256, split=split)
        lines = [json.dumps(case) for case in cases]
    else:
        lines = Path(queries_path).read_text(encoding="utf-8").splitlines()
    n_queries = sum(1 for line in lines if _is_query_line(line))

    owns_store = store is None
    if store is None:
        from esdc.corpus.store import CorpusStore

        store = CorpusStore()

    hits = dict.fromkeys(ks, 0)
    latencies: list[float] = []
    try:
        with _progress_with_status("eval", n_queries, "queries") as p:
            for lineno, line in enumerate(lines, 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if isinstance(row, dict) and "_meta" in row:
                        continue
                    if "families" in row and "split" in row and locked_sha256 is None:
                        raise ValueError("locked cases require locked_sha256")
                    query = row["query"]
                    if not isinstance(query, str) or not isinstance(
                        row["expected"], list
                    ):
                        raise ValueError("expected query string and array of sources")
                    if not all(isinstance(s, str) and s for s in row["expected"]):
                        raise ValueError("invalid source identifier")
                    expected = set(row["expected"])
                    cls = row_class(row)
                except (ValueError, KeyError, TypeError) as e:
                    report.failures.append(f"line {lineno}: {e}")
                    continue

                p.file(query[:40])
                report.n_attempted += 1
                start = time.perf_counter()
                try:
                    result = store.search(query, limit=max(ks), rerank=rerank)
                except Exception as exc:
                    report.failures.append(
                        f"line {lineno}: search {type(exc).__name__}"
                    )
                    continue
                finally:
                    latencies.append((time.perf_counter() - start) * 1000)
                    p.advance()

                try:
                    results = SearchHits(result, max(ks))
                except (KeyError, TypeError, ValueError):
                    report.failures.append(
                        f"line {lineno}: search {result.get('status')}: "
                        f"{result.get('message', '')}"
                    )
                    continue

                report.n_queries += 1
                cr = report.by_class.setdefault(cls, ClassReport())
                cr.add(cls, expected, results, ks)
                if answer is not None:
                    ar = report.answers.setdefault(cls, AnswerReport())
                    try:
                        ar.add(row, answer(query, deepcopy(results)), documents or {})
                    except Exception as exc:
                        report.failures.append(
                            f"line {lineno}: answer {type(exc).__name__}"
                        )
                    cr.abstention = ar.negative_success.rate
                if cls == NEGATIVE_CLASS or not expected:
                    continue
                report.n_positive += 1
                for k in ks:
                    top = results[:k]
                    if any(
                        r.get("doc_id") in expected or r.get("file_name") in expected
                        for r in top
                    ):
                        hits[k] += 1
    finally:
        if owns_store:
            store.close()

    if report.n_positive:
        report.pass_at = {k: hits[k] / report.n_positive for k in ks}
    if latencies:
        report.mean_latency_ms = sum(latencies) / len(latencies)
        report.p50_ms = percentile(latencies, 0.5)
        report.p95_ms = percentile(latencies, 0.95)
    return report


@dataclass
class Metric:
    hits: int = 0
    total: int = 0

    def record(self, success: bool):
        self.total += 1
        self.hits += int(success)

    @property
    def rate(self) -> float | None:
        return self.hits / self.total if self.total else None


def _contains(text: str, fact: str) -> bool:
    return bool(
        fact and re.search(r"(?<!\w)" + re.escape(fact) + r"(?!\w)", text, re.I)
    )


def reconstruct(source: dict, pages: list[str]) -> bool:
    """Verify a quote against canonical page slices, including both boundaries.

    Slices include their original separators. Offsets are zero-based, end
    exclusive in the concatenated source; physical pages are one-based.
    """
    start, end = source.get("start_char"), source.get("end_char")
    text = "".join(pages)
    if (
        type(start) is not int
        or type(end) is not int
        or not 0 <= start < end <= len(text)
    ):
        return False
    quote = text[start:end]
    if not quote.strip() or source.get("quote", quote) != quote:
        return False
    for key, value in (("markdown_sha256", text), ("quote_sha256", quote)):
        if key in source and source[key] != hashlib.sha256(value.encode()).hexdigest():
            return False
    offset = 0
    touched = []
    for i, page in enumerate(pages, 1):
        if start < offset + len(page) and end > offset:
            touched.append(i)
        offset += len(page)
    return (
        source.get("start_page", source.get("page")) == touched[0]
        and source.get("end_page", source.get("page")) == touched[-1]
        and ("quote" in source or "quote_sha256" in source)
        and ("page" not in source or touched == [source["page"]])
    )


def _matches(source: dict, label: dict | str) -> bool:
    if isinstance(label, str):
        return label == source.get("doc_id", source.get("source_id"))
    return bool(label) and all(k in source and source[k] == v for k, v in label.items())


@dataclass
class AnswerReport:
    """Score emitted answer text and citations; never infer refusal from rank.

    `accepted_answers` enables exact reviewed wording (especially refusals).
    Otherwise `required_facts` and `forbidden_facts` are literal phrases, not
    an entailment judge. `allowed_sources` and `required_sources` accept IDs
    or partial reference dictionaries. Use dictionaries for versioned rows.
    """

    grounded: Metric = field(default_factory=Metric)
    facts: Metric = field(default_factory=Metric)
    citations: Metric = field(default_factory=Metric)
    reconstructed: Metric = field(default_factory=Metric)
    complete: Metric = field(default_factory=Metric)
    negative_success: Metric = field(default_factory=Metric)
    false_refusal: Metric = field(default_factory=Metric)
    wrong_revision: int = 0
    review: list[str] = field(default_factory=list)

    def add(
        self, row: dict, response: dict, documents: Mapping[str, list[str]]
    ) -> bool:
        text = response["text"].strip()
        sources = response.get("sources", [])
        refused = response.get("abstained") is True
        reason = row.get("abstain_if")
        negative = bool(reason or row_class(row) == NEGATIVE_CLASS)
        ok = bool(text) and text in row.get("accepted_answers", [text])
        ok &= not any(_contains(text, fact) for fact in row.get("forbidden_facts", []))
        for fact in row.get("required_facts", []):
            present = _contains(text, fact)
            self.facts.record(present)
            ok &= present
        allowed = row.get("allowed_sources", row["expected"])
        required = row.get("required_sources", row["expected"])
        location = {
            k: row[k]
            for k in ("section_id", "page", "start_page", "end_page")
            if k in row
        }
        valid = []
        for source in sources:
            correct = any(_matches(source, label) for label in allowed)
            if doc_id := source.get("doc_id"):
                if location and len(row["expected"]) == 1:
                    correct &= _matches(source, location)
                if doc_id in documents:
                    rebuilt = reconstruct(source, documents[doc_id])
                    self.reconstructed.record(rebuilt)
                    correct &= rebuilt
                elif documents or any(
                    k in source
                    for k in ("page", "start_page", "end_page", "quote", "quote_sha256")
                ):
                    correct = False
            self.citations.record(correct)
            ok &= correct
            if correct:
                valid.append(source)
        if negative:
            ok &= refused and not response.get("claims") and not sources
            ok &= not reason or response.get("reason") == reason
            self.negative_success.record(ok)
        else:
            self.false_refusal.record(refused)
            complete = bool(valid) and all(
                any(_matches(s, label) for s in valid) for label in required
            )
            self.complete.record(complete)
            ok &= complete and not refused
            for key in (
                "entity_id",
                "revision_id",
                "rule_id",
                "date",
                "as_of",
                "report_year",
            ):
                if key in row and response.get(key) != row[key]:
                    if key == "revision_id":
                        self.wrong_revision += 1
                    ok = False
            if location:
                ok &= any(_matches(s, location) for s in valid)
            self.grounded.record(ok)
        if not ok:
            self.review.append(
                str(row.get("id", self.grounded.total + self.negative_success.total))
            )
        return ok


def _is_query_line(line: str) -> bool:
    """Check if a line is a query row (not _meta header)."""
    try:
        obj = json.loads(line)
        return isinstance(obj, dict) and "query" in obj and "_meta" not in obj
    except (json.JSONDecodeError, TypeError):
        return False


class DiagnosticSearch:
    """Opt-in retrieval comparisons on one authorized snapshot.

    The caller provides access-scoped bodies and metadata. No implicit store
    access. An ambiguous explicit number is never resolved by ranking.
    """

    def __init__(self, store, bodies, metadata):
        from esdc.corpus.query_gen import letter_index

        self.store = store
        self.docs = {d["doc_id"]: d for d in metadata}
        scoped = [body for body in bodies if body[0] in self.docs]
        self.numbers = letter_index(scoped)
        self.text = {doc_id: md for doc_id, _, md in scoped}

    def search(
        self,
        query,
        limit=10,
        rerank=None,
        *,
        seed_filter=None,
        enrich=False,
        candidates=None,
    ):
        from esdc.corpus.citations import extract_letter_numbers, metadata_number

        numbers = extract_letter_numbers(query, query=True)
        if (literal := metadata_number(query)) and literal in self.numbers:
            numbers = [literal]
        if numbers:
            results = []
            for number in numbers:
                ids = self.numbers.get(number, set())
                if len(ids) > 1:
                    return {"status": "ambiguous", "results": [], "count": len(ids)}
                if ids:
                    results.append(self.docs[next(iter(ids))])
        elif seed_filter:
            results = [
                d
                for d in self.docs.values()
                if (d.get("wk_name") or [None])[0] == seed_filter["wk_name"]
                and str(d.get("doc_date"))[:4] == str(seed_filter["year"])
            ]
        elif candidates is not None:
            results = [r for r in candidates if r["doc_id"] in self.docs]
        else:
            response = self.store.search(query, limit=limit, rerank=rerank)
            if response.get("status") != "success":
                return response
            results = [r for r in response["results"] if r["doc_id"] in self.docs]
        if enrich:
            # Retain the first five unique candidates before adding one-hop references.
            primary = list(dict.fromkeys(r["doc_id"] for r in results))
            expanded = dict.fromkeys(primary[:5])
            for doc_id in primary:
                for number in extract_letter_numbers(self.text.get(doc_id, "")):
                    targets = self.numbers.get(number, set())
                    if len(targets) == 1 and doc_id not in targets:
                        expanded.update(dict.fromkeys(targets))
            expanded.update(dict.fromkeys(primary))
            results = [self.docs[key] for key in expanded]
        return {
            "status": "success" if results else "no_results",
            "results": results[:limit],
            "count": len(results),
            "truncated": len(results) > limit,
        }

    def compare(self, rows, *, ks=(1, 5, 10), pool=50, rerank=None):
        """Score unique documents from a shared pool against explicit refinements.

        `seed_filter` must come from the question. Only the structured arm
        receives it. Both comparison arms retain explicit-number disambiguation.
        """
        if not ks or min(ks) < 1 or pool < max(ks):
            raise ValueError("candidate pool must cover all k")
        reports = {name: {} for name in ("hybrid", "references", "structured")}
        for row in rows:
            query, cls = row["query"], row_class(row)
            base = self.store.search(query, limit=pool, rerank=rerank)
            ids = dict.fromkeys(r["doc_id"] for r in SearchHits(base, pool))
            candidates = [self.docs[key] for key in ids if key in self.docs]
            for name, classes in reports.items():
                hits = candidates
                if name != "hybrid":
                    hits = self.search(
                        query,
                        limit=max(ks),
                        candidates=candidates,
                        seed_filter=row.get("seed_filter")
                        if name == "structured"
                        else None,
                        enrich=name == "references",
                    )["results"]
                classes.setdefault(cls, ClassReport()).add(
                    cls, set(row["expected"]), hits, ks
                )
        return reports


def native_navigation(conn, *, limit: int = 3):
    """Bind an existing read connection; navigation cannot change global ranks."""
    from esdc.corpus.navigation import search_within_document

    def navigate(query: str, doc_id: str) -> dict:
        return search_within_document(conn, doc_id, query=query, limit=limit)

    return navigate


@dataclass
class Trial:
    retrieval: dict[str, ClassReport] = field(default_factory=dict)
    answers: dict[str, AnswerReport] = field(default_factory=dict)
    outcomes: dict[str, bool] = field(default_factory=dict)
    latency_ms: list[float] = field(default_factory=list)
    failures: dict[str, str] = field(default_factory=dict)
    usage: list[dict] = field(default_factory=list)


def paired_eval(
    rows: list[dict],
    store,
    answer: Callable[[str, list[dict]], dict],
    native: Callable[[str, str], dict],
    documents: Mapping[str, list[str]],
    *,
    pageindex: Callable[[str, str], dict] | None = None,
    ks: tuple[int, ...] = (1, 5, 10),
) -> dict:
    """Compare hybrid (A), native (B) and approved PDF replay (C).

    Pass only the common authorized PDF subset when enabling C. In the
    locked phase latency excludes shared retrieval. In the full phase each
    arm searches afresh. Callbacks see no labels or other arms' mutations.
    """
    if not rows or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("nonempty cases with unique IDs required")
    if len({r.get("split") for r in rows}) > 1:
        raise ValueError("mixed evaluation partitions")
    arms = {"A": None, "B": native}
    if pageindex is not None:
        arms["C"] = pageindex
    report: dict[str, Any] = {"C": "not_evaluated" if pageindex is None else "replay"}

    def retrieve(query):
        response = store.search(query, limit=max(ks))
        return SearchHits(response, max(ks))

    for mode in ("locked", "full"):
        trials = {arm: Trial() for arm in arms}
        for i, row in enumerate(rows):
            case, query, cls = row["id"], row["query"], row_class(row)
            try:
                shared = retrieve(query) if mode == "locked" else None
            except Exception as exc:
                for trial in trials.values():
                    trial.failures[case] = type(exc).__name__
                continue
            order = list(arms)
            offset = i % len(order)
            for arm in order[offset:] + order[:offset]:
                trial = trials[arm]
                start = time.perf_counter()
                try:
                    results = deepcopy(
                        shared if shared is not None else retrieve(query)
                    )
                    if navigate := arms[arm]:
                        local = {}
                        for hit in results:
                            doc_id = hit["doc_id"]
                            if doc_id not in local:
                                evidence = navigate(query, doc_id)
                                if evidence.get("status", "success") not in (
                                    "success",
                                    "no_results",
                                ):
                                    raise RuntimeError("navigation failed")
                                local[doc_id] = evidence
                            hit["navigation"] = local[doc_id]
                    response = answer(query, deepcopy(results))
                    trial.latency_ms.append((time.perf_counter() - start) * 1000)
                    if "usage" in response:
                        trial.usage.append(response["usage"])
                    trial.retrieval.setdefault(cls, ClassReport()).add(
                        cls, set(row["expected"]), results, ks
                    )
                    trial.outcomes[case] = trial.answers.setdefault(
                        cls, AnswerReport()
                    ).add(row, response, documents)
                except Exception as exc:
                    trial.failures[case] = type(exc).__name__
        report[mode] = trials
        report[f"{mode}_pairs"] = {
            arm: paired_difference(trials["A"], trials[arm])
            for arm in arms
            if arm != "A"
        }
    return report


def paired_difference(baseline: Trial, variant: Trial) -> dict:
    """Only matched observations contribute; failures remain visible per arm."""
    common = baseline.outcomes.keys() & variant.outcomes.keys()
    changes = {
        k: int(variant.outcomes[k]) - int(baseline.outcomes[k]) for k in sorted(common)
    }
    return {
        "n": len(common),
        "delta": sum(changes.values()) / len(common) if common else None,
        "review": [k for k, delta in changes.items() if delta],
    }
