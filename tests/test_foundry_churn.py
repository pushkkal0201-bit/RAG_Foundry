"""Deterministic differential tests for copy-on-write BM25 snapshots."""
import random
import unittest
from concurrent.futures import ThreadPoolExecutor

from serviette.server.bm25 import Bm25Index
from serviette.server.incremental import IncrementalIndex


class ChurnTests(unittest.TestCase):
    def test_updates_and_concurrent_snapshot_readers(self):
        rng = random.Random(2026)
        words = ["alpha", "beta", "gamma", "delta", "ticket", "price"]
        queries = ["alpha", "beta beta", "ticket price", "missing", ""]
        def hit(i):
            return {"text": " ".join(rng.choices(words, k=rng.randrange(1, 12))),
                    "metadata": {"id": i}}
        def check(snapshot, baseline):
            for q in queries:
                for k in (0, 1, 5, 30):
                    actual, expected = snapshot.search(q, k), baseline.search(q, k)
                    self.assertEqual([h["metadata"] for h in actual],
                                     [h["metadata"] for h in expected])
                    for a, b in zip(actual, expected):
                        self.assertAlmostEqual(a["score"], b["score"], places=12)
        rows = [hit(i) for i in range(100)]
        snapshot = IncrementalIndex(rows, False)
        with ThreadPoolExecutor(max_workers=4) as pool:
            for step in range(60):
                old = snapshot
                baseline = Bm25Index(rows, False)
                pending = pool.submit(check, old, baseline)
                rows = list(rows)
                rows.pop(rng.randrange(len(rows)))
                rows[rng.randrange(len(rows))] = hit(1000 + step)
                rows.append(hit(2000 + step))
                if step % 5 == 0:
                    rows.append(dict(rows[0], metadata={"id": 3000 + step}))
                rng.shuffle(rows)
                snapshot = IncrementalIndex(rows, False, old)
                check(snapshot, Bm25Index(rows, False))
                pending.result()
        empty = IncrementalIndex([], False, snapshot)
        check(empty, Bm25Index([], False))
