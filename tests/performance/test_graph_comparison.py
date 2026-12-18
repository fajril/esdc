"""Offline, same-snapshot graph comparison. Each peak includes a fresh interpreter."""

import hashlib
import json
import multiprocessing
import platform
import random
import sys
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from contextlib import closing
from threading import Barrier
from time import perf_counter
from unittest.mock import patch

import pytest

from esdc.configs import Config
from esdc.corpus.evaluate import percentile
from tests.knowledge.conftest import POD_DURI, POD_DURI_REV1, _seed_knowledge_world
from tests.performance.benchmark_evaluation import source_sha

SEED = 73
REPEATS = 3


def _run_backend(path, backend):
    import resource

    from esdc.chat.domain_knowledge.instance_graph import InstanceGraphManager

    with (
        patch.object(Config, "get_db_dir", return_value=path.parent),
        patch.object(Config, "get_cache_dir", return_value=path.parent / "cache"),
        patch.object(
            Config,
            "get_iris_config",
            return_value=Config.IRIS_DEFAULTS | {"graph_backend": backend},
        ),
        closing(InstanceGraphManager(sqlite_path=path)) as graph,
    ):
        operations = {
            "ambiguous": lambda: graph.find("Duri", entity_type="pod"),
            "exact": lambda: graph.find(POD_DURI, entity_type="pod"),
            "neighbors": lambda: graph.neighbors("pod", POD_DURI),
            "in": lambda: graph.traverse("pod", POD_DURI, direction="in"),
            "out": lambda: graph.traverse("pod", POD_DURI, direction="out"),
        }
        for depth in (1, 2, 3):
            operations[f"depth{depth}"] = lambda d=depth: graph.traverse(
                "document", "DOC-A", depth=d
            )
        for day in ("2021-12-31", "2022-01-01", "2022-01-02"):
            operations[day] = lambda date=day: graph.traverse(
                "pod", POD_DURI_REV1, as_of=date, depth=2
            )
        start = perf_counter()
        cold = operations["exact"]()
        cold_ms = (perf_counter() - start) * 1000
        assert graph.is_available() and graph._backend == backend
        generation = graph._build_markers
        assert generation and cold[0]["entity_id"] == POD_DURI
        rng = random.Random(SEED)
        outputs = {}
        timings = {k: [] for k in operations}
        for _ in range(REPEATS):
            for key in rng.sample(list(operations), len(operations)):
                start = perf_counter()
                result = operations[key]()
                timings[key].append((perf_counter() - start) * 1000)
                if key in ("exact", "ambiguous"):
                    result = [(r["entity_type"], r["entity_id"]) for r in result]
                assert outputs.setdefault(key, result) == result
        assert len(outputs["ambiguous"]) >= 2
        assert outputs["neighbors"] and outputs["depth3"]["sources"]
        for depth in (1, 2, 3):
            paths = outputs[f"depth{depth}"]["paths"]
            assert max(p["depth"] for p in paths) == depth
            for route in paths:
                nodes = {(n["entity_type"], n["entity_id"]) for n in route["nodes"]}
                assert len(nodes) == route["depth"] + 1
        ready = Barrier(2, timeout=30)

        def reader(_):
            ready.wait()
            start = perf_counter()
            result = operations["depth3"]()
            elapsed = (perf_counter() - start) * 1000
            assert result == outputs["depth3"]
            return elapsed

        with ThreadPoolExecutor(max_workers=2) as pool:
            timings["concurrent"] = list(pool.map(reader, range(2)))
        assert generation == graph._build_markers
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        measurements = {
            "backend": backend,
            "generation": generation[:2],
            "cold_ms": cold_ms,
            "peak_rss_bytes": peak if sys.platform == "darwin" else peak * 1024,
            "warm": {
                k: {
                    "n": len(v),
                    "p50_ms": percentile(v, 0.5),
                    "p95_ms": percentile(v, 0.95),
                }
                for k, v in timings.items()
            },
        }
        return generation, outputs, measurements


@pytest.mark.skipif(sys.platform == "win32", reason="requires POSIX peak RSS")
def test_same_graph_generation(tmp_path, monkeypatch, record_property):
    from esdc.knowledge.linker import run_deterministic_linking
    from esdc.knowledge.store import KnowledgeStore
    from esdc.pod_registry.store import get_sqlite_connection

    monkeypatch.setattr(Config, "get_db_dir", lambda: tmp_path)
    monkeypatch.setattr(Config, "get_iris_config", lambda: Config.IRIS_DEFAULTS.copy())
    monkeypatch.setattr(Config, "get_cache_dir", lambda: tmp_path / "cache")
    path = tmp_path / "graph.sqlite"
    with closing(get_sqlite_connection(path)) as conn:
        _seed_knowledge_world(conn)
        store = KnowledgeStore(conn)
        store.ensure_tables()
        run_deterministic_linking(conn, None, store)
        conn.commit()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    baseline = None
    reference = None
    for backend in ("ladybug", "sqlite"):
        with ProcessPoolExecutor(
            max_workers=1, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            generation, outputs, metrics = pool.submit(
                _run_backend, path, backend
            ).result()
        assert hashlib.sha256(path.read_bytes()).hexdigest() == digest
        metrics.update(
            seed=SEED,
            repeats=REPEATS,
            corpus_sha256=digest,
            sha=source_sha(),
            device=platform.platform(),
        )
        record_property(backend, json.dumps(metrics))
        if baseline is None:
            baseline = generation, outputs
            reference = metrics
        else:
            assert (generation, outputs) == baseline
            assert reference is not None
            # Timing and RSS are observations; shared CI hosts cannot qualify a release.
            comparison = {
                "peak_within_baseline": metrics["peak_rss_bytes"]
                <= reference["peak_rss_bytes"],
                "slower_p95": [
                    k
                    for k, v in metrics["warm"].items()
                    if v["p95_ms"] > reference["warm"][k]["p95_ms"]
                ],
            }
            record_property("graph_comparison", json.dumps(comparison))
