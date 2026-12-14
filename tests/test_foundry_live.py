"""Foundry snapshot, routing and evidence contract regression tests."""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from serviette.config.schema import ServietteConfig
from serviette.server.bm25 import Bm25Index
from serviette.server.evidence import verify
from serviette.server.hybrid import KeywordHybridMixin, fusion_weights
from serviette.server.incremental import IncrementalIndex
from serviette.server.main import create_app
from serviette.server.ranking import rrf_merge


class SnapshotTests(unittest.TestCase):
    def test_mutations_match_full_rebuild(self):
        rng = random.Random(70)
        rows = []
        previous = None
        for step in range(100):
            rows = rows.copy()
            if rows and rng.random() < 0.5:
                rows.pop(rng.randrange(len(rows)))
            if rng.random() < 0.8:
                text = rng.choice(["a", "b b", "a c", "", "猫", "x y z " * 12])
                rows.append({"text": text, "metadata": {"id": step}})
            rng.shuffle(rows)
            current = IncrementalIndex(rows, False, previous)
            baseline = Bm25Index(rows, False)
            for q in ("b b a", "猫", "a c", "x y", "???"):
                self.assertEqual(current.search(q, 7), baseline.search(q, 7))
            previous = current

    def test_snapshot_isolation(self):
        first = IncrementalIndex([{"text": "a b"}, {"text": "d"}], False)
        second = IncrementalIndex([{"text": "a c"}, {"text": "d"}], False, first)
        self.assertEqual(second.tokenized, 1)
        self.assertIs(second._postings["d"], first._postings["d"])
        self.assertEqual(second.search("b", 2), [])
        self.assertEqual(first.search("b", 2)[0]["text"], "a b")
        self.assertEqual(IncrementalIndex([], False, second).search("a", 1), [])

    def test_routing(self):
        self.assertEqual(fusion_weights("simple query"), [1, 1])
        self.assertEqual(fusion_weights("TICKET_42"), [1, 1.5])
        self.assertEqual(fusion_weights("how do I restart the system safely"), [1.25, 1])
        with self.assertRaises(ValueError):
            rrf_merge([[]], 1, weights=[float("nan")])

    def test_reject_invalid_citations(self):
        for raw in ('{}', 'oops', '{"quotes":[{"source":true,"quote":"x"}]}',
                    '{"quotes":[{"source":2,"quote":"x"}]}',
                    '{"quotes":[{"source":1,"quote":"x"},{"source":1,"quote":"fake"}]}'):
            self.assertEqual(verify(raw, ["x"])[1], [])
        self.assertEqual(verify('{"quotes":[]}', ["x"]), ("no_evidence", []))


class IntegrationTests(unittest.IsolatedAsyncioTestCase):
    async def test_hybrid(self):
        db = KeywordHybridMixin()
        db._init_hybrid(SimpleNamespace(hybrid=True, hybrid_incremental=True,
                                         hybrid_adaptive=True, hybrid_refresh_seconds=None))
        db._hybrid_version = AsyncMock(side_effect=[(2, 1), (2, 1), (2, 2), (2, 2)])
        db._hybrid_fetch_all = AsyncMock(side_effect=[
            [{"text": "ID42"}, {"text": "keep"}],
            [{"text": "ID51"}, {"text": "keep"}],
        ])
        vector = [{"text": "other"}]
        self.assertEqual((await db._fuse(vector, "ID42", 1, False))[0]["text"], "ID42")
        self.assertEqual(await db._fuse(vector, "ID42", 1, False), vector)
        self.assertEqual(db._bm25.tokenized, 1)

    async def test_commit_during_scan_does_not_publish_stale_snapshot(self):
        db = KeywordHybridMixin()
        db._init_hybrid(SimpleNamespace(hybrid=True, hybrid_incremental=True))
        db._hybrid_version = AsyncMock(side_effect=[(1, 1), (1, 2), (1, 2), (1, 2)])
        db._hybrid_fetch_all = AsyncMock(side_effect=[[{"text": "old"}], [{"text": "new"}]])
        self.assertEqual(await db._keyword_hits("old", 1, False), [])
        self.assertIsNone(db._bm25)
        hits = await db._keyword_hits("new", 1, False)
        self.assertEqual(hits[0]["text"], "new")

    async def test_evidence_route(self):
        config = ServietteConfig(vector_db={"type": "duckdb", "path": "stub"}, embedder={},
                                 server={"serve_frontend": False})
        accessor = SimpleNamespace(supports_catalog=False, retrieve_ex=AsyncMock(return_value=[
            {"text": "📄 Cost 129 EUR", "score": 1.0}
        ]))
        llm = SimpleNamespace(complete=AsyncMock(side_effect=[
            '{"quotes":[{"source":1,"quote":"129 EUR"}]}',
            '{"quotes":[{"source":1,"quote":"199 EUR"}]}',
        ]))
        app = create_app(config, accessor=accessor, llm=llm,
                         embedder=SimpleNamespace(embed=AsyncMock(return_value=[1.0])))
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://test") as client:
            url = "/api/v1/rag/evidence"
            data = {"query": "Price?"}
            result = (await client.post(url, json=data)).raise_for_status().json()
            c = result["citations"][0]
            self.assertEqual(result["sources"][0]["text"][c["start"]:c["end"]], "129 EUR")
            self.assertEqual(result["answer"], "129 EUR [1]")
            invalid = (await client.post(url, json=data)).json()
            self.assertEqual((invalid["status"], invalid["answer"]), ("unverified", ""))
            accessor.retrieve_ex.return_value = []
            self.assertEqual((await client.post(url, json=data)).json()["status"], "no_evidence")
            self.assertEqual(llm.complete.await_count, 2)
            self.assertEqual((await client.post(url, json={**data, "k": 21})).status_code, 422)
