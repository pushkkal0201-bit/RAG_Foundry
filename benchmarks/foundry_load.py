"""Bounded loopback HTTP load test. No production target or model credentials."""

import asyncio
import hashlib
import json
import math
import platform
import socket
import threading
import time
from collections import Counter

import httpx
import uvicorn

from serviette.config.schema import ServietteConfig
from serviette.server.hybrid import KeywordHybridMixin
from serviette.server.main import create_app


class HashEmbedder:
    """Sparse signed-free hash features for the isolated retrieval fixture."""

    async def embed(self, text):
        counts = Counter(int.from_bytes(hashlib.blake2b(t.encode(), digest_size=2).digest(),
                                        "big") % 4096 for t in text.lower().split())
        norm = math.hypot(*counts.values())
        return {i: count / norm for i, count in counts.items()}

    async def close(self):
        pass


class MemoryStore(KeywordHybridMixin):
    supports_catalog = False

    def __init__(self, config, count):
        self._init_hybrid(config)
        self.rows = [
            {"text": f"ticket{i} team{i%17} product{i%23} support request details",
             "metadata": {"id": i}} for i in range(count)
        ]

    async def _hybrid_count(self):
        return len(self.rows)

    async def _hybrid_fetch_all(self, with_embeddings):
        return self.rows

    async def retrieve_ex(self, embedding, k, *, query_text, with_embeddings):
        scores = [sum(w * row.get(t, 0) for t, w in embedding.items()) for row in self.vectors]
        ids = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        vector = [dict(self.rows[i], score=scores[i]) for i in ids]
        return await self._fuse(vector, query_text, k, with_embeddings)

    async def stats(self):
        return {"chunks": len(self.rows)}

    async def close(self):
        await self._close_hybrid()


async def build(count):
    config = ServietteConfig(
        vector_db={"type": "duckdb", "path": "unused", "hybrid": True,
                   "hybrid_incremental": True, "hybrid_adaptive": True,
                   "hybrid_refresh_seconds": None},
        embedder={}, server={"serve_frontend": False, "observability": True},
    )
    embedder = HashEmbedder()
    db = MemoryStore(config.vector_db, count)
    db.vectors = [await embedder.embed(row["text"]) for row in db.rows]
    return create_app(config, accessor=db, embedder=embedder)


async def exercise(port, count, requests=120):
    async with httpx.AsyncClient(base_url=f"http://127.0.0.1:{port}", trust_env=False,
                                 timeout=10) as client:
        async def ask(i):
            target = (i * 37) % count
            payload = {"query": f"ticket{target} product{target%23}", "k": 5}
            response = await client.post("/api/v1/retrieve", json=payload)
            rows = response.raise_for_status().json()["results"]
            if len(rows) != 5 or rows[0]["metadata"]["id"] != target:
                raise ValueError("Unexpected top result")

        for i in range(10):
            await ask(i)
        results = []
        for concurrency in (1, 4, 12):
            samples = []
            errors = Counter()

            async def worker(offset):
                for i in range(offset, requests, concurrency):
                    start = time.perf_counter()
                    try:
                        await ask(i)
                    except (httpx.HTTPError, ValueError, KeyError, IndexError) as exc:
                        errors[type(exc).__name__] += 1
                    finally:
                        samples.append((time.perf_counter() - start) * 1000)

            begin = time.perf_counter()
            await asyncio.gather(*(worker(i) for i in range(concurrency)))
            duration = time.perf_counter() - begin
            samples.sort()
            results.append({"concurrency": concurrency, "requests": len(samples),
                            "failures": dict(errors), "seconds": round(duration, 3),
                            "successful_rps": round((len(samples)-sum(errors.values()))/duration, 2),
                            **{f"p{p}_ms": round(samples[math.ceil(p*len(samples)/100)-1], 2)
                               for p in (50, 95, 99)}})
        stats = (await client.get("/api/v1/observability")).raise_for_status().json()
        return {"python": platform.python_version(), "chunks": count, "warmup": 10,
                "server_requests": stats["routes"]["retrieve"]["requests"], "runs": results}


def main():
    count = 1000
    app = asyncio.run(build(count))
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        server = uvicorn.Server(uvicorn.Config(app, log_level="error", access_log=False))
        thread = threading.Thread(target=server.run, kwargs={"sockets": [sock]}, daemon=True)
        thread.start()
        try:
            for _ in range(100):
                if server.started:
                    break
                time.sleep(.05)
            if not server.started:
                raise RuntimeError("Local server failed to start")
            report = asyncio.run(exercise(sock.getsockname()[1], count))
            print(json.dumps(report, indent=2))
            if report["server_requests"] != 370 or any(row["failures"] for row in report["runs"]):
                raise SystemExit(1)
        finally:
            server.should_exit = True
            thread.join(timeout=5)


if __name__ == "__main__":
    main()
