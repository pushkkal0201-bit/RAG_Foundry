"""Repeatable semantic cache checks with controlled vectors and source revisions."""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from serviette.config.schema import EvidenceCacheConfig, ServietteConfig
from serviette.server.main import create_app
from serviette.server.semantic_cache import EvidenceCache, make_key


def key(q, v=(1, 0), k=5):
    return make_key(q, v, [], k)


class CacheTests(unittest.TestCase):
    def test_expiry_and_recency(self):
        now = [0]
        cache = EvidenceCache(EvidenceCacheConfig(max_entries=2, ttl_seconds=10), lambda: now[0])
        cache.store(key("a1"), "first")
        cache.store(key("b2"), "second")
        now[0] = 9
        self.assertEqual(cache.lookup(key("a1")), "first")
        cache.store(key("c3"), "third")
        self.assertIsNone(cache.lookup(key("b2")))
        now[0] = 10
        self.assertIsNone(cache.lookup(key("a1")))
        self.assertEqual(cache.stats()["evictions"], 1)
        self.assertEqual(cache.stats()["expired"], 1)

    def test_nearest_and_exact(self):
        cache = EvidenceCache(EvidenceCacheConfig())
        cache.store(key("first"), "A")
        cache.store(key("second", (1, .1)), "B")
        self.assertEqual(cache.lookup(key("near", (1, .01))), "A")
        self.assertEqual(cache.lookup(key("second")), "B")
        self.assertIsNone(cache.lookup(key("different", (0, 1))))
        self.assertIsNone(cache.lookup(key("different", (1, 0, 0))))

    def test_guards(self):
        cache = EvidenceCache(EvidenceCacheConfig())
        cache.store(key('price "Team" 2026'), "A")
        for q in ('price "Team" 2025', 'price "Go" 2026', 'not price "Team" 2026'):
            self.assertIsNone(cache.lookup(key(q)))
        self.assertIsNone(cache.lookup(key('price "Team" 2026', k=1)))
        self.assertIsNone(key("q", (0, 0)))
        self.assertIsNone(key("q", (float("nan"), 0)))

    def test_identical_vectors_with_different_constraints(self):
        for left, right in [
            ("limit -5", "limit 5"), ("limit 5%", "limit 5"),
            ("limit <5", "limit >5"), ("ID_A", "id_a"), ("SKU-RED", "SKU-BLUE"),
            ("region EU", "region US"), ("access enabled", "access disabled"),
            ("allow access", "deny access"), ("eligible", "not eligible"),
        ]:
            with self.subTest(left=left, right=right):
                cache = EvidenceCache(EvidenceCacheConfig())
                cache.store(key(left), "A")
                self.assertIsNone(cache.lookup(key(right)))

    def test_order_and_metadata(self):
        a = SimpleNamespace(text="a", metadata={"page": 1})
        b = SimpleNamespace(text="b", metadata={})
        original = make_key("q", [1], [a, b], 2)
        self.assertNotEqual(original, make_key("q", [1], [b, a], 2))
        a.metadata["page"] = 2
        self.assertNotEqual(original, make_key("q", [1], [a, b], 2))


def quote(text):
    return json.dumps({"quotes": [{"source": 1, "quote": text}]})


class CacheIntegration(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.store = SimpleNamespace(supports_catalog=False, stats=AsyncMock(return_value={}),
                                     retrieve_ex=AsyncMock(return_value=[{"text": "49", "score": 1}]))
        self.model = SimpleNamespace(complete=AsyncMock(return_value=quote("49")))
        self.embedder = SimpleNamespace(embed=AsyncMock(return_value=[1, 0]))
        config = ServietteConfig(vector_db={"type": "duckdb", "path": "stub"}, embedder={},
                                 server={"serve_frontend": False}, rag={"evidence_cache": {}})
        app = create_app(config, accessor=self.store, llm=self.model, embedder=self.embedder)
        self.client = httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test")
        self.addAsyncCleanup(self.client.aclose)

    async def ask(self, query="price"):
        res = await self.client.post("/api/v1/rag/evidence", json={"query": query})
        return res.raise_for_status().json()

    async def test_reuse_edit_and_delete(self):
        self.assertEqual((await self.ask())["answer"], "49 [1]")
        await self.ask()
        self.embedder.embed.return_value = [1, .01]
        self.assertEqual((await self.ask("cost"))["answer"], "49 [1]")
        self.assertEqual(self.model.complete.await_count, 1)
        self.store.retrieve_ex.return_value = [{"text": "59", "score": 1}]
        self.model.complete.return_value = quote("59")
        self.assertEqual((await self.ask())["answer"], "59 [1]")
        self.store.retrieve_ex.return_value = []
        self.assertEqual((await self.ask())["status"], "no_evidence")
        self.assertEqual(self.model.complete.await_count, 2)
        self.assertEqual(self.embedder.embed.await_count, 5)
        self.assertEqual(self.store.retrieve_ex.await_count, 5)
        counters = (await self.client.get("/api/v1/stats")).json()["evidence_cache"]
        self.assertEqual((counters["exact"], counters["semantic"], counters["misses"]), (1, 1, 2))

    async def test_reject_invalid_output(self):
        self.model.complete.side_effect = [quote("fake"), "bad", quote("49")]
        for status in ("unverified", "invalid_output", "matched", "matched"):
            self.assertEqual((await self.ask())["status"], status)
        self.assertEqual(self.model.complete.await_count, 3)

    async def test_corrupt_hit_is_verified(self):
        from unittest.mock import patch

        with patch.object(EvidenceCache, "lookup", return_value=quote("invented")):
            response = await self.ask()
        self.assertEqual(response["status"], "matched")
        self.assertEqual(response["answer"], "49 [1]")
        self.model.complete.assert_awaited_once()

    async def test_unsupported_and_ambiguous_abstentions_are_not_cached(self):
        self.model.complete.return_value = '{"quotes":[]}'
        for question in ("Who founded the company?", "Which one?", "Which one?"):
            self.assertEqual((await self.ask(question))["status"], "no_evidence")
        self.assertEqual(self.model.complete.await_count, 3)
