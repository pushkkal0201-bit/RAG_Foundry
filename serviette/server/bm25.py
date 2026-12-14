"""Minimal in-process BM25 index shared by hybrid-capable accessors.

Kept dependency-free on purpose: hybrid search must not pull in a search
library for backends (embedded DuckDB, Qdrant) whose native keyword scoring
serviette does not use yet. Tens of thousands of chunks tokenize in well
under a second; the accessors cap corpus size and fall back to pure vector
search beyond it — at that scale a backend-native sparse index is the right
tool (native sparse-vector hybrid is planned).
"""

from __future__ import annotations

import heapq
import math
import re
from collections import Counter
from typing import Any

_TOKEN_RE = re.compile(r"\w+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


class Bm25Index:
    """Okapi BM25 (k1=1.5, b=0.75) over pre-built hit dicts.

    ``hits`` are accessor result dicts (``text`` / ``metadata`` and optionally
    ``embedding``); :meth:`search` returns the same dicts with a BM25
    ``score``. ``doc_count`` and ``has_embeddings`` let the owning accessor
    decide when a rebuild is due.
    """

    _K1 = 1.5
    _B = 0.75

    def __init__(self, hits: list[dict[str, Any]], has_embeddings: bool) -> None:
        self.has_embeddings = has_embeddings
        self.doc_count = len(hits)
        self._hits = hits
        # Build in two passes over the postings. Preserve the original arithmetic
        # order so both float scores and equal-score ordering remain stable.
        raw: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for row, hit in enumerate(hits):
            tokens = _tokenize(hit["text"])
            lengths.append(len(tokens))
            for token, frequency in Counter(tokens).items():
                raw.setdefault(token, []).append((row, frequency))

        n = self.doc_count
        average = sum(lengths) / n if n else 0.0
        self._postings: dict[str, list[tuple[int, float]]] = {}
        while raw:
            token, entries = raw.popitem()
            df = len(entries)
            idf = math.log(1.0 + (n - df + 0.5) / (df + 0.5))
            weighted = []
            for row, frequency in entries:
                # Nonempty postings imply a positive average document length.
                denom = frequency + self._K1 * (
                    1 - self._B + self._B * lengths[row] / average
                )
                weighted.append((row, idf * frequency * (self._K1 + 1) / denom))
            self._postings[token] = weighted

    def search(self, query: str, k: int) -> list[dict[str, Any]]:
        """Visit only matching postings. Break ties by original corpus order."""
        return [{**self._hits[i], "score": score} for i, score in self._rank(query, k)]

    def _rank(self, query: str, k: int) -> list[tuple[int, float]]:
        if k <= 0:
            return []
        scores: dict[int, float] = {}
        for token in _tokenize(query):
            for row, weight in self._postings.get(token, ()):
                scores[row] = scores.get(row, 0.0) + weight

        rows = heapq.nsmallest(k, scores, key=lambda row: (-scores[row], row))
        return [(row, scores[row]) for row in rows]

    def explain(self, query: str, k: int) -> list[dict[str, Any]]:
        """Return per-token BM25 contributions for the winning rows only."""
        ranked = self._rank(query, k)
        if not ranked:
            return []
        evidence: dict[int, dict[str, float]] = {i: {} for i, _ in ranked}
        for token, count in Counter(_tokenize(query)).items():
            for row, weight in self._postings.get(token, ()):
                if row in evidence:
                    evidence[row][token] = weight * count
        return [
            {**self._hits[i], "score": score, "terms": evidence[i]}
            for i, score in ranked
        ]
