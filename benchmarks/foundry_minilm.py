"""CPU MiniLM retrieval through the production DuckDB accessor on the demo corpus."""

import asyncio
import json
import tempfile
from pathlib import Path

import duckdb
import numpy as np
import onnxruntime as ort
from huggingface_hub import hf_hub_download
from tokenizers import Tokenizer

from benchmarks.foundry_eval import CORPUS, LABELS, evaluate, passages
from serviette.config.schema import DuckDbConfig
from serviette.server.accessors.duckdb import DuckDbAccessor

MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def encode(texts, revision, batch_size=32):
    if batch_size < 1 or not texts:
        raise ValueError("Positive batch size and nonempty texts required")
    def download(name):
        return hf_hub_download(MODEL, name, revision=revision)

    tokenizer = Tokenizer.from_file(download("tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    session = ort.InferenceSession(download("onnx/model.onnx"), providers=["CPUExecutionProvider"])
    result = []
    for start in range(0, len(texts), batch_size):
        tokens = tokenizer.encode_batch(texts[start:start + batch_size])
        inputs = {k: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
                  for k, attr in (("input_ids", "ids"), ("attention_mask", "attention_mask"),
                                  ("token_type_ids", "type_ids"))}
        hidden = session.run(None, {i.name: inputs[i.name] for i in session.get_inputs()})[0]
        mask = inputs["attention_mask"][:, :, None]
        pooled = (hidden * mask).sum(axis=1) / mask.sum(axis=1)
        vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if vectors.shape != (len(tokens), 384) or not np.isfinite(vectors).all():
            raise ValueError("Invalid embedding output")
        result.extend(vectors.tolist())
    return result


async def run(path, revision):
    docs = list(passages(CORPUS))
    labels = json.loads(LABELS.read_text(encoding="utf-8"))
    vectors = encode([d["text"] for d in docs] + list(labels), revision)
    config = DuckDbConfig(path=path, hybrid=True, hybrid_adaptive=True, hybrid_incremental=True)
    with duckdb.connect(path) as db:
        db.execute("CREATE TABLE serviette_embeddings (text VARCHAR, metadata JSON, embedding DOUBLE[])")
        db.executemany("INSERT INTO serviette_embeddings VALUES (?, ?, ?)",
                       [(d["text"], json.dumps(d["metadata"]), vectors[i]) for i, d in enumerate(docs)])
    accessor = DuckDbAccessor(config)

    def ids(hits):
        return [f"{h['metadata']['path']}:{h['metadata']['line']}" for h in hits]

    try:
        rankings = {}
        queries = list(zip(labels, vectors[len(docs):], strict=True))
        for q, vector in queries:
            rankings[q] = ids(await accessor.retrieve(vector, len(docs)))
        reports = []
        for k in [3, 5]:
            report = evaluate(CORPUS, labels, k, rankings)
            for q, vector in queries:
                hits = await accessor.retrieve_ex(vector, k, query_text=q, with_embeddings=False)
                if ids(hits) != report["details"][q]["adaptive"]["ids"]:
                    raise ValueError(f"Accessor/evaluator mismatch at k={k}: {q}")
            report["vector_source"] = MODEL
            print("MINILM", revision, k, json.dumps(report["means"]), flush=True)
            reports.append(report)
        return {"model": MODEL, "revision": revision, "reports": reports}
    finally:
        await accessor.close()


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        revision = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
        result = asyncio.run(run(str(Path(folder) / "test.duckdb"), revision))
        Path("minilm-results.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
