"""Monitor windows, privacy and ASGI integration."""

import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock

import httpx

from serviette.config.schema import ServietteConfig
from serviette.server.main import create_app
from serviette.server.observability import Monitor


def build(enabled=True):
    config = ServietteConfig(vector_db={"type": "duckdb", "path": "stub"}, embedder={},
                             server={"serve_frontend": False, "observability": enabled},
                             rag={"evidence_cache": {}})
    return create_app(
        config, accessor=SimpleNamespace(supports_catalog=False, retrieve_ex=AsyncMock(
            return_value=[{"text": "private source", "score": 1}])),
        embedder=SimpleNamespace(embed=AsyncMock(return_value=[1, 0])),
        llm=SimpleNamespace(complete=AsyncMock(
            return_value='{"quotes":[{"source":1,"quote":"private source"}]}')),
    )


class MonitorTests(unittest.IsolatedAsyncioTestCase):
    def test_window(self):
        now = [0]
        monitor = Monitor(lambda: now[0])
        for ms in range(1, 101):
            monitor.record("retrieve", 200, ms / 1000)
        report = monitor.snapshot()
        self.assertEqual(report["routes"]["retrieve"]["p95_ms"], 95)
        self.assertEqual(report["routes"]["retrieve"]["p50_ms"], 50)
        self.assertEqual(report["requests_per_10s"][-1], 100)
        now[0] = 300
        self.assertEqual(sum(monitor.snapshot()["requests_per_10s"]), 0)
        for _ in range(513):
            monitor.record("rag", 503, .1)
        self.assertEqual(monitor.snapshot()["routes"]["rag"]["samples"], 512)
        self.assertEqual(monitor.snapshot()["routes"]["rag"]["server_errors"], 513)

    async def test_disabled(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=build(False)),
                                     base_url="http://test") as client:
            for url in ("/observability", "/api/v1/observability"):
                self.assertEqual((await client.get(url)).status_code, 404)

    async def test_metrics(self):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=build()),
                                     base_url="http://test") as client:
            self.assertIn("Retrieval monitor", (await client.get("/observability")).text)
            for _ in range(2):
                response = await client.post("/api/v1/rag/evidence", json={"query": "secret"})
                response.raise_for_status()
            await client.post("/retrieve", json={})
            await client.get("/api/v1/observability")
            result = await client.get("/api/v1/observability")
            self.assertNotIn("secret", result.text)
            self.assertNotIn("private source", result.text)
            self.assertEqual(result.headers["cache-control"], "no-store")
            data = result.json()
            self.assertEqual(sum(data["requests_per_10s"]), 3)
            self.assertEqual(data["routes"]["retrieve"]["client_errors"], 1)
            self.assertEqual(data["cache"]["exact"], 1)
            self.assertEqual(data["evidence"]["matched"], 2)
