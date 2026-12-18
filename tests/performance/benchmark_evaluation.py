"""Offline service measurements and conservative quality comparisons.

Run each backend in a fresh process for meaningful peak RSS. Supply a pinned
source SHA, model and prompt, including for fixed-response experiments.
"""

import hashlib
import json
import math
import platform
import random
import sys
from concurrent.futures import CancelledError
from subprocess import CalledProcessError, check_output
from time import perf_counter

from esdc.corpus.evaluate import Metric, percentile


def source_sha():
    """Installed distributions may have no checkout to identify."""
    try:
        return check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, CalledProcessError):
        return "unavailable"


def benchmark(rows, documents, index, request, *, sha, model, prompt, seed, repeats):
    """Time indexing and repeated requests. Missing usage remains unmeasured.

    index() returns index bytes; request(query) returns input_tokens,
    output_tokens, calls and cost (in a single fixed currency) or None.
    """
    import resource

    if not all((sha, model, prompt, rows, documents)) or repeats < 1:
        raise ValueError("missing benchmark input")
    pages = sum(map(len, documents.values()))
    if not pages:
        raise ValueError("empty corpus")
    data = json.dumps(documents, sort_keys=True, ensure_ascii=False).encode()
    start = perf_counter()
    size = index()
    indexing_ms = (perf_counter() - start) * 1000
    result = {
        "sha": sha,
        "corpus_sha256": hashlib.sha256(data).hexdigest(),
        "cases_sha256": hashlib.sha256(
            json.dumps(rows, sort_keys=True).encode()
        ).hexdigest(),
        "model": model,
        "prompt": prompt,
        "seed": seed,
        "device": platform.platform(),
        "n": len(rows),
        "repeats": repeats,
        "attempts": len(rows) * repeats,
        "pages": pages,
        "indexing_ms": indexing_ms,
        "index_bytes": size,
        "timeouts": 0,
        "cancelled": 0,
        "failures": [],
    }
    times = []
    usage = []
    rng = random.Random(seed)
    for _ in range(repeats):
        for row in rng.sample(rows, len(rows)):
            start = perf_counter()
            try:
                counters = request(row["query"])
            except TimeoutError:
                result["timeouts"] += 1
            except CancelledError:
                result["cancelled"] += 1
            except Exception as exc:
                result["failures"].append((row["id"], type(exc).__name__))
            else:
                times.append((perf_counter() - start) * 1000)
                if counters is not None:
                    usage.append(counters)
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    result.update(
        peak_rss_bytes=rss if sys.platform == "darwin" else rss * 1024,
        successful=len(times),
        p50_ms=percentile(times, 0.5),
        p95_ms=percentile(times, 0.95),
        measured_usage=len(usage),
    )
    for key in ("input_tokens", "output_tokens", "calls", "cost"):
        result[key] = sum(u[key] for u in usage) if usage else None
    if len(usage) == result["attempts"]:
        result.update(
            calls_per_document=result["calls"] / (len(documents) * repeats),
            cost_per_1000_pages=result["cost"] * 1000 / (pages * repeats),
            tokens_per_answer=(result["input_tokens"] + result["output_tokens"])
            / len(usage),
        )
    return result


def service_limits(a, b, *, long=False):
    """Compare like workloads only. None means insufficient measurements."""
    for key in ("corpus_sha256", "cases_sha256", "seed", "n", "repeats", "device"):
        if a[key] != b[key]:
            raise ValueError(f"unpaired benchmark: {key}")
    if any(r["successful"] != r["attempts"] for r in (a, b)):
        return None
    if long and any("tokens_per_answer" not in r for r in (a, b)):
        return None
    return b["p95_ms"] <= (1.30 if long else 1.10) * a["p95_ms"] and (
        not long or b["tokens_per_answer"] <= 1.25 * a["tokens_per_answer"]
    )


def _wilson(metric, z):
    p, n = metric.rate, metric.total
    center = p + z**2 / (2 * n)
    margin = z * math.sqrt((p * (1 - p) + z**2 / (4 * n)) / n)
    scale = 1 + z**2 / n
    return (center - margin) / scale, (center + margin) / scale


def threshold(metric: Metric, minimum=0.95):
    """Wilson 95% interval; keep comparison mode when a boundary is uncertain."""
    if not metric.total:
        return "not_evaluated"
    lower, upper = _wilson(metric, 1.96)
    if lower >= minimum:
        return "pass"
    if upper < minimum:
        return "fail"
    return "inconclusive"


def answer_limits(rows, a, b):
    """Evaluate paired answers on independently sampled, labeled cases.

    Conservative simultaneous intervals for win/loss shares keep small
    improvements in comparison mode. No deployment action is taken.
    """
    keys = {row["id"] for row in rows}
    if any(t.failures or t.outcomes.keys() != keys for t in (a, b)):
        return {"status": "incomplete"}
    result = {}
    for cls, score in b.answers.items():
        refused = score.false_refusal
        result[cls] = {
            "citations": threshold(score.citations),
            "negative_success": threshold(score.negative_success),
            "positive_acceptance": threshold(
                Metric(refused.total - refused.hits, refused.total)
            ),
            "wrong_revision": score.wrong_revision,
            "unverified_quotes": score.reconstructed.total - score.reconstructed.hits,
        }
    long = [
        r["id"] for r in rows if r.get("class") == "long" and not r.get("abstain_if")
    ]
    if long:
        delta = [int(b.outcomes[k]) - int(a.outcomes[k]) for k in long]
        lower = _wilson(Metric(delta.count(1), len(long)), 2.242)[0]
        upper = _wilson(Metric(delta.count(-1), len(long)), 2.242)[1]
        result["long"]["grounded"] = (
            "pass" if lower - upper >= 0.05 else threshold(b.answers["long"].grounded)
        )
    return result


def retrieval_regressions(a, b):
    """Flag absent measurements and drops over one percentage point per class."""
    issues = []
    for cls, ref in a.retrieval.items():
        if not ref.n_positive:
            continue
        candidate = b.retrieval.get(cls)
        if not candidate or candidate.n_positive != ref.n_positive:
            issues.append((cls, "sample"))
            continue
        for name in ("pass_at", "recall_at", "complete_at"):
            rates = getattr(candidate, name)
            for k, rate in getattr(ref, name).items():
                if k not in rates or rates[k] + 0.01 < rate:
                    issues.append((cls, name, k))
    return issues
