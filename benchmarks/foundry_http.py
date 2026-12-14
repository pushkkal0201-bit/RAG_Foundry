"""Loopback HTTP and real DuckDB churn smoke test. No external inference."""

import asyncio
import json
import multiprocessing
import socket
import tempfile
import time
from pathlib import Path
from unittest.mock import AsyncMock

import duckdb
import httpx
import uvicorn

from serviette.config.schema import ServietteConfig
from serviette.server.accessors.duckdb import DuckDbAccessor
from serviette.server.main import create_app


def write(path, revision):
    for attempt in range(500):
        try:
            db = duckdb.connect(path)
            break
        except duckdb.IOException as error:
            if "lock" not in str(error) or attempt == 499:
                raise
            time.sleep(0.01)
    with db:
        db.execute("BEGIN")
        db.execute(
            "CREATE TABLE IF NOT EXISTS serviette_embeddings (text VARCHAR, metadata JSON, embedding DOUBLE[])"
        )
        db.execute("DELETE FROM serviette_embeddings")
        for name in ["alpha", "beta"] if revision % 2 else ["alpha"]:
            db.execute(
                "INSERT INTO serviette_embeddings VALUES (?, ?, [1.,0.])",
                [f"{name} {revision}", json.dumps({"seen_at": revision})],
            )
        db.execute("COMMIT")


def churn(path):
    for revision in range(1, 41):
        write(path, revision)
        time.sleep(0.05)


async def run(path):
    write(path, 0)
    config = ServietteConfig(
        vector_db={"type": "duckdb", "path": path, "hybrid": True, "hybrid_incremental": True},
        embedder={},
        server={"serve_frontend": False},
    )
    store = DuckDbAccessor(config.vector_db)
    embedder = AsyncMock()
    embedder.embed.return_value = [1.0, 0.0]
    app = create_app(config, accessor=store, embedder=embedder)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        url = f"http://127.0.0.1:{sock.getsockname()[1]}/api/v1/retrieve"
        server = uvicorn.Server(uvicorn.Config(app, lifespan="off", log_level="error"))
        task = asyncio.create_task(server.serve(sockets=[sock]))
        writer = multiprocessing.get_context("spawn").Process(target=churn, args=(path,))
        try:
            while not server.started:
                if task.done():
                    raise RuntimeError("server startup failed")
                await asyncio.sleep(0.01)
            async with httpx.AsyncClient(timeout=30, trust_env=False) as client:

                async def read():
                    response = await client.post(url, json={"query": "alpha beta", "k": 5})
                    hits = response.raise_for_status().json()["results"]
                    if not hits or len({h["metadata"]["seen_at"] for h in hits}) != 1:
                        raise AssertionError(hits)
                    return sorted(h["text"] for h in hits)

                await read()
                writer.start()
                count = 0
                start = time.monotonic()
                while writer.is_alive() or count < 160:
                    await asyncio.gather(*(read() for _ in range(8)))
                    count += 8
                elapsed = time.monotonic() - start
                writer.join()
                if writer.exitcode or await read() != ["alpha 40"]:
                    raise AssertionError("writer failed or final revision stale")
                print(json.dumps({"requests": count, "seconds": elapsed, "qps": count / elapsed}))
        finally:
            if writer.is_alive():
                writer.terminate()
                writer.join()
            server.should_exit = True
            await task
            await store.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        asyncio.run(run(str(Path(folder) / "index.duckdb")))
