"""Regression tests for RAG_Foundry's inverted BM25 implementation."""

import math
import random
import re
import unittest
from types import SimpleNamespace

from serviette.server.bm25 import Bm25Index
from serviette.server.hybrid import KeywordHybridMixin


def scan(hits, query, k):
    """Independent, deliberately slow reference for tiny test corpora."""
    docs = [re.findall(r"\w+", h["text"].lower()) for h in hits]
    avg = sum(map(len, docs)) / max(len(docs), 1)
    ranked = []
    for hit, words in zip(hits, docs):
        score = 0.0
        for term in re.findall(r"\w+", query.lower()):
            tf = words.count(term)
            if tf:
                df = sum(term in d for d in docs)
                idf = math.log(1.0 + (len(docs) - df + 0.5) / (df + 0.5))
                score += idf * tf * 2.5 / (tf + 1.5 * (0.25 + 0.75 * len(words) / avg))
        if score:
            ranked.append({**hit, "score": score})
    return sorted(ranked, key=lambda h: -h["score"])[:k]


class SparseTest(unittest.TestCase):
    def test_randomized_equivalence(self):
        rng = random.Random(81)
        vocab = ["aa", "BB", "c_2", "42", "é", "猫", "!"]
        for _ in range(35):
            hits = [
                {"text": " ".join(rng.choices(vocab, k=rng.randrange(12))), "id": i}
                for i in range(rng.randrange(30))
            ]
            index = Bm25Index(hits, False)
            for _ in range(10):
                query = " ".join(rng.choices(vocab + ["missing"], k=rng.randrange(8)))
                k = rng.randrange(32)
                self.assertEqual(index.search(query, k), scan(hits, query, k))

    def test_ties_follow_corpus_order(self):
        hits = [{"text": "red"}, {"text": "blue"}]
        self.assertEqual(Bm25Index(hits, False).search("blue red", 1)[0]["text"], "red")

    def test_empty(self):
        for hits in ([], [{"text": "!!!"}]):
            self.assertEqual(Bm25Index(hits, False).search("dog", 5), [])

    def test_payload_and_repetition(self):
        hit = {"text": "dog", "metadata": {"page": 2}, "embedding": [1.0]}
        index = Bm25Index([hit], True)
        self.assertEqual(index.search("dog dog", 2), scan([hit], "dog dog", 2))
        self.assertNotIn("score", hit)
        self.assertEqual(index.search("dog", 0), [])


class MemoryBackend(KeywordHybridMixin):
    def __init__(self):
        self._init_hybrid(SimpleNamespace(hybrid=True, hybrid_refresh_seconds=None))
        self.text = "alpha"
        self.scans = 0

    async def _hybrid_version(self):
        return 1, self.text

    async def _hybrid_fetch_all(self, with_embeddings):
        self.scans += 1
        return [{"text": self.text, "metadata": {"path": "a"}}]


class HybridTest(unittest.IsolatedAsyncioTestCase):
    async def test_vector_version_prevents_cross_revision_fusion(self):
        db = MemoryBackend()
        old_vector = [{"text": "alpha"}]
        old_version = await db._hybrid_version()
        db.text = "beta"
        hits = await db._fuse(old_vector, "beta", 2, False, version=old_version)
        self.assertEqual(hits, old_vector)
        self.assertIsNone(db._bm25)
        self.assertEqual((await db._fuse([], "beta", 2, False))[0]["text"], "beta")

    async def test_cache_and_edit(self):
        db = MemoryBackend()
        self.assertEqual((await db._fuse([], "alpha", 1, False))[0]["text"], "alpha")
        await db._fuse([], "alpha", 1, False)
        self.assertEqual(db.scans, 1)
        db.text = "beta"
        self.assertEqual(await db._fuse([], "alpha", 1, False), [])
        self.assertEqual((await db._fuse([], "beta", 1, False))[0]["text"], "beta")
        self.assertEqual(db.scans, 2)
        await db._close_hybrid()


class InspectorTest(unittest.TestCase):
    def test_term_weights(self):
        index = Bm25Index([{"text": "red blue"}, {"text": "blue"}], False)
        query = "red red blue missing"
        results = index.explain(query, 2)
        for actual, expected in zip(results, index.search(query, 2), strict=True):
            self.assertAlmostEqual(sum(actual.pop("terms").values()), expected["score"])
            self.assertEqual(actual, expected)
        self.assertEqual(index.explain("absent", 2), [])

    def test_demo(self):
        from pathlib import Path

        from serviette.foundry import passages

        root = Path(__file__).resolve().parents[1] / "serviette" / "demo" / "corpus"
        best = Bm25Index(list(passages(root)), False).explain("129 EUR", 1)[0]
        self.assertEqual(best["metadata"]["path"], "pricing.md")
        self.assertIn("129", best["terms"])
        source = (root / "pricing.md").read_text(encoding="utf-8").splitlines()
        self.assertEqual(source[best["metadata"]["line"] - 1], best["text"].splitlines()[0])
