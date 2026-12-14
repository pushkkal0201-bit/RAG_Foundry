"""Serial Linux CPU benchmark. Run from the repo with bash benchmarks/scifact.sh."""

import json
import platform
import resource
import statistics
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
import tokenizers

from benchmarks.foundry_beir import load_dataset
from benchmarks.foundry_eval import metrics
from serviette.server.bm25 import Bm25Index
from serviette.server.hybrid import fusion_weights
from serviette.server.ranking import rrf_merge


def encoder(folder):
    tokenizer = tokenizers.Tokenizer.from_file(str(folder / "tokenizer.json"))
    tokenizer.enable_truncation(max_length=256)
    tokenizer.enable_padding()
    options = ort.SessionOptions()
    options.intra_op_num_threads = 2
    session = ort.InferenceSession(
        str(folder / "model.onnx"), options, providers=["CPUExecutionProvider"]
    )

    def encode(texts):
        tokens = tokenizer.encode_batch(texts)
        arrays = {
            name: np.array([getattr(t, attr) for t in tokens], dtype=np.int64)
            for name, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        hidden = session.run(None, {i.name: arrays[i.name] for i in session.get_inputs()})[0]
        pooled = (hidden * arrays["attention_mask"][:, :, None]).sum(axis=1)
        vectors = pooled / np.linalg.norm(pooled, axis=1, keepdims=True)
        if not np.isfinite(vectors).all():
            raise ValueError("nonfinite embeddings")
        return vectors

    return encode


def run(folder):
    docs, queries, labels, hashes = load_dataset(folder / "scifact", "test")
    rows = list(docs.values())
    k = 10
    start = perf_counter()
    index = Bm25Index(rows, False)
    sparse_seconds = perf_counter() - start
    start = perf_counter()
    encode = encoder(folder)
    matrix = np.vstack(
        [encode([r["text"] for r in rows[i : i + 16]]) for i in range(0, len(rows), 16)]
    )
    dense_seconds = perf_counter() - start

    def search(query, method):
        if method == "bm25":
            return index.search(query, k)
        scores = matrix @ encode([query])[0]
        dense = [rows[i] for i in np.argsort(-scores, kind="stable")[:k]]
        if method == "dense":
            return dense
        sparse = index.search(query, k)
        weights = fusion_weights(query) if method == "adaptive" else None
        return rrf_merge([dense, sparse], k, weights=weights) if sparse else dense

    results = {}
    for method in ("bm25", "dense", "fixed", "adaptive"):
        times, details = [], {}
        for q, grades in sorted(labels.items()):
            start = perf_counter()
            hits = search(queries[q], method)
            times.append(perf_counter() - start)
            ids = [h["metadata"]["id"] for h in hits]
            details[q] = {"ids": ids, **metrics(ids, grades, k)}
        results[method] = {
            **{
                m: statistics.mean(d[m] for d in details.values())
                for m in ("recall", "mrr", "ndcg")
            },
            "p50_ms": statistics.median(times) * 1000,
            "p95_ms": np.percentile(times, 95) * 1000,
            "qps": len(times) / sum(times),
            "details": details,
        }
    return {
        "k": k,
        "split": "test",
        "documents": len(rows),
        "queries": len(labels),
        "sha256": hashes,
        "cpu": next(
            line.split(":")[1].strip()
            for line in Path("/proc/cpuinfo").read_text().splitlines()
            if line.startswith("model name")
        ),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "onnxruntime": ort.__version__,
        "tokenizers": tokenizers.__version__,
        "sparse_seconds": sparse_seconds,
        "dense_seconds": dense_seconds,
        "peak_rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "results": results,
    }


if __name__ == "__main__":
    print(json.dumps(run(Path(sys.argv[1])), indent=2))
