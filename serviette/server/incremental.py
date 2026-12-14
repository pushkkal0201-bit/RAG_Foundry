"""Immutable BM25 snapshots with copy-on-write term postings."""

import heapq
import math
from collections import Counter

from serviette.server.bm25 import Bm25Index, _tokenize


class IncrementalIndex:
    """Share unchanged term buckets. Duplicate passages still count as distinct rows."""

    def __init__(self, hits, has_embeddings, previous=None):
        self._hits = hits
        self.doc_count = len(hits)
        self.has_embeddings = has_embeddings
        self._rows = {}
        for i, hit in enumerate(hits):
            self._rows.setdefault(hit["text"], []).append(i)

        old = previous._terms if previous is not None else {}
        self._terms = old.copy()
        self._postings = previous._postings.copy() if previous is not None else {}
        removed = old.keys() - self._rows.keys()
        added = self._rows.keys() - old.keys()
        self.tokenized = len(added)
        touched = set()

        def writable(token):
            if token not in touched:
                self._postings[token] = self._postings.get(token, {}).copy()
                touched.add(token)
            return self._postings[token]

        for text in removed:
            for token in self._terms.pop(text)[0]:
                del writable(token)[text]
        for text in added:
            tokens = _tokenize(text)
            counts = Counter(tokens)
            self._terms[text] = counts, len(tokens)
            for token, frequency in counts.items():
                writable(token)[text] = frequency
        for token in touched:
            if not self._postings[token]:
                del self._postings[token]

        total = sum(self._terms[t][1] * len(rows) for t, rows in self._rows.items())
        self._average = total / max(self.doc_count, 1)

    def search(self, query, k):
        if k <= 0:
            return []
        scores = {}
        # Document frequency and length normalization change even for untouched
        # terms after a deletion. Compute them against this snapshot only.
        for token in _tokenize(query):
            bucket = self._postings.get(token)
            if not bucket:
                continue
            df = sum(len(self._rows[t]) for t in bucket)
            idf = math.log(1.0 + (self.doc_count - df + 0.5) / (df + 0.5))
            for text, tf in bucket.items():
                length = self._terms[text][1]
                b, k1 = Bm25Index._B, Bm25Index._K1
                denom = tf + k1 * (1 - b + b * length / self._average)
                scores[text] = scores.get(text, 0.0) + idf * tf * (k1 + 1) / denom
        candidates = ((-score, i) for t, score in scores.items() for i in self._rows[t])
        return [{**self._hits[i], "score": -s} for s, i in heapq.nsmallest(k, candidates)]
