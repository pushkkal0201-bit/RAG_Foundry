"""Compare document-level BM25, MiniLM, fixed and adaptive RRF on BEIR."""
import argparse
import json
import statistics
import time
from pathlib import Path

from benchmarks.foundry_beir import load_dataset
from benchmarks.foundry_eval import metrics
from serviette.server.bm25 import Bm25Index
from serviette.server.hybrid import fusion_weights
from serviette.server.ranking import rrf_merge

REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
MODEL = "sentence-transformers/all-MiniLM-L6-v2"
METHODS = ("bm25", "vector", "fixed", "adaptive")


def compare(docs, queries, labels, rankings, cutoffs=(3, 5, 10)):
    """Score the same judged queries at each cutoff; use service fusion semantics."""
    if not labels or set(rankings) != set(labels) or not cutoffs or min(cutoffs) < 1:
        raise ValueError("Positive cutoffs and exactly the judged query rankings required")
    index = Bm25Index(list(docs.values()), False)
    reports = []
    for k in sorted(set(cutoffs)):
        details = {}
        for q, grades in sorted(labels.items()):
            ids = rankings[q]
            if len(ids) < min(max(cutoffs), len(docs)) or len(set(ids)) != len(ids) or any(d not in docs for d in ids):
                raise ValueError(f"Invalid or incomplete dense ranking for {q}")
            vector = [docs[d] for d in ids[:k]]
            sparse = index.search(queries[q], k)
            ranks = {
                "bm25": sparse, "vector": vector,
                "fixed": rrf_merge([vector, sparse], k) if sparse else vector,
                "adaptive": rrf_merge([vector, sparse], k, weights=fusion_weights(queries[q])) if sparse else vector,
            }
            row = {}
            for name, hits in ranks.items():
                result = [hit["metadata"]["id"] for hit in hits]
                row[name] = {"ids": result, **metrics(result, grades, k)}
            details[q] = row
        means = {name: {m: statistics.mean(row[name][m] for row in details.values())
                        for m in ("recall", "mrr", "ndcg")} for name in METHODS}
        reports.append({"k": k, "means": means, "details": details})
    return reports


def dense_rankings(docs, queries, labels, depth, batch_size):
    import numpy as np
    from benchmarks.foundry_minilm import encode

    keys = list(docs)
    judged = sorted(labels)
    vectors = np.asarray(encode([docs[d]["text"] for d in keys] +
                                [queries[q] for q in judged], REVISION, batch_size), dtype=np.float32)
    corpus = vectors[:len(keys)]
    result = {}
    for q, query in zip(judged, vectors[len(keys):], strict=True):
        scores = corpus @ query
        order = np.argsort(-scores, kind="stable")[:depth]
        result[q] = [keys[i] for i in order]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", choices=["train", "dev", "test"], default="test")
    parser.add_argument("--cutoffs", type=int, nargs="+", default=[3, 5, 10])
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.cutoffs) < 1 or args.batch_size < 1:
        parser.error("cutoffs and batch size must be positive")
    docs, queries, labels, fingerprints = load_dataset(args.dataset, args.split)
    start = time.perf_counter()
    ranks = dense_rankings(docs, queries, labels, max(args.cutoffs), args.batch_size)
    reports = compare(docs, queries, labels, ranks, args.cutoffs)
    report = {"model": MODEL, "revision": REVISION, "split": args.split,
              "documents": len(docs), "queries": len(labels), "sha256": fingerprints,
              "batch_size": args.batch_size, "elapsed_seconds": time.perf_counter() - start,
              "reports": reports}
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps([{"k": row["k"], "means": row["means"]} for row in reports], indent=2))


if __name__ == "__main__":
    main()
