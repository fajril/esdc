"""Per-graph full-text indexes for read-only LadybugDB projections."""

from __future__ import annotations

import logging
import math
import re
import threading
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from heapq import nsmallest
from typing import Any, cast

import real_ladybug as lb

logger = logging.getLogger(__name__)

# Both backends take literal words. Keep digits in codes (E3, PRJ-001) and
# split on punctuation, including underscores in volume names.
_WORD = re.compile(r"[^\W_]+")
_MAX_QUERY_CHARS = 4096
_MAX_TERMS = 64


@dataclass(frozen=True)
class SearchIndex:
    """Only properties participate in scoring; keys and extras can be returned."""

    name: str
    properties: tuple[str, ...]
    key: str = "code"
    extra: tuple[str, ...] = ()

    @property
    def columns(self) -> tuple[str, ...]:
        return tuple(dict.fromkeys((self.key, *self.properties, *self.extra)))


class _BM25:
    """Immutable inverted index with independent statistics for each node table."""

    def __init__(self, index: SearchIndex, rows: Iterable[list[Any]]) -> None:
        self._key = index.key
        self._docs: list[dict[str, Any]] = []
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths = []
        columns = index.columns
        for i, row in enumerate(rows):
            doc = dict(zip(columns, row, strict=True))
            self._docs.append(doc)
            counts = Counter(
                word
                for prop in index.properties
                for word in _WORD.findall(str(doc[prop] or "").casefold())
            )
            lengths.append(sum(counts.values()))
            for word, count in counts.items():
                self._postings[word].append((i, count))

        # BM25 with k1=1.2 and b=0.75. Empty indexes have no postings.
        avg = (sum(lengths) / len(lengths) if lengths else 0) or 1
        self._norm = [1.2 * (0.25 + 0.75 * length / avg) for length in lengths]

    def find(self, terms: list[str], top_k: int) -> list[dict[str, Any]]:
        scores: dict[int, float] = defaultdict(float)
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log1p((len(self._docs) - df + 0.5) / (df + 0.5))
            for i, tf in postings:
                scores[i] += idf * (tf * 2.2) / (tf + self._norm[i])

        best = nsmallest(
            top_k, scores, key=lambda i: (-scores[i], self._docs[i][self._key])
        )
        return [{**self._docs[i], "score": scores[i]} for i in best]


class GraphSearch:
    """Prefer locally installed FTS, falling back independently for each index.

    Never run INSTALL on the chat path: LadybugDB's download can block the
    graph initialization lock. Each new graph checks for a local extension.
    """

    def __init__(self, conn: lb.Connection, indexes: Mapping[str, SearchIndex]) -> None:
        self._conn = conn
        self._indexes = indexes
        self._native: set[str] = set()
        self._offline: dict[str, _BM25] = {}
        self._lock = threading.Lock()
        try:
            conn.execute("LOAD EXTENSION FTS")
        except Exception as exc:
            logger.info("Using offline graph BM25 | error=%s", type(exc).__name__)
            return

        for table, index in indexes.items():
            props = ", ".join(f"'{p}'" for p in index.properties)
            try:
                conn.execute(
                    f"CALL CREATE_FTS_INDEX('{table}', '{index.name}', "
                    f"[{props}], stemmer := 'indonesian')"
                )
                self._native.add(table)
            except Exception as exc:
                logger.warning(
                    "Native graph FTS creation failed | table=%s error=%s",
                    table,
                    type(exc).__name__,
                )

    def find(self, table: str, text: str, top_k: int) -> list[dict[str, Any]]:
        index = self._indexes.get(table)
        if index is None or type(top_k) is not int or not 0 < top_k < 2**63:
            return []
        words = _WORD.findall(text[:_MAX_QUERY_CHARS].casefold())
        terms = list(dict.fromkeys(words))[:_MAX_TERMS]
        if not terms:
            return []

        # Only schema identifiers, alphanumeric tokens and an integer can
        # enter the table-function literals. Never interpolate raw input.
        columns = ", ".join(f"node.{prop}" for prop in index.columns)
        with self._lock:
            if table in self._native:
                try:
                    query = " ".join(terms)
                    result = self._conn.execute(
                        f"CALL QUERY_FTS_INDEX('{table}', '{index.name}', "
                        f"'{query}', top := {top_k}) RETURN {columns}, score"
                    )
                    fields = (*index.columns, "score")
                    return [dict(zip(fields, row, strict=True)) for row in result]
                except Exception as exc:
                    self._native.remove(table)
                    logger.warning(
                        "Native graph FTS query failed | table=%s error=%s",
                        table,
                        type(exc).__name__,
                    )

            # Read the projected graph once, including real DuckDB project
            # names. Lazy construction keeps traversal independent of search.
            if table not in self._offline:
                result = self._conn.execute(f"MATCH (node:{table}) RETURN {columns}")
                self._offline[table] = _BM25(index, cast(Iterable[list[Any]], result))
            offline = self._offline[table]
        return offline.find(terms, top_k)
