"""Evaluate BM25 on a locally downloaded BEIR-format dataset; no network access."""
import argparse
import hashlib
import json
import statistics
from pathlib import Path

from serviette.server.bm25 import Bm25Index
from benchmarks.foundry_eval import metrics


def load_dataset(root, split="test"):
    root = Path(root)
    paths = [root / "corpus.jsonl", root / "queries.jsonl", root / "qrels" / (split + ".tsv")]
    def records(path):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if line.strip():
                    yield json.loads(line)
    docs = {}
    for row in records(paths[0]):
        key = str(row["_id"])
        if key in docs:
            raise ValueError("duplicate corpus ID")
        docs[key] = {"text": (row.get("title", "") + " " + row["text"]).strip(),
                     "metadata": {"id": key}}
    queries = {}
    for row in records(paths[1]):
        key = str(row["_id"])
        if key in queries:
            raise ValueError("duplicate query ID")
        queries[key] = row["text"]
    labels = {}
    seen = set()
    with paths[2].open(encoding="utf-8") as stream:
        if next(stream).strip().split("\t") != ["query-id", "corpus-id", "score"]:
            raise ValueError("unexpected qrels header")
        for line in stream:
            q, d, grade = line.rstrip("\n").split("\t")
            grade = int(grade)
            if q not in queries or d not in docs or not 0 <= grade <= 3:
                raise ValueError("invalid qrel")
            if (q, d) in seen:
                raise ValueError("duplicate qrel")
            seen.add((q, d))
            if grade:
                labels.setdefault(q, {})[d] = grade
    if not docs or not labels:
        raise ValueError("empty corpus or positive qrels")
    def digest(path):
        h = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                h.update(chunk)
        return h.hexdigest()
    return docs, queries, labels, {p.name: digest(p) for p in paths}


def evaluate(root, split="test", k=10):
    if k < 1:
        raise ValueError("k must be positive")
    docs, queries, labels, fingerprints = load_dataset(root, split)
    index = Bm25Index(list(docs.values()), False)
    details = {}
    for q, grades in sorted(labels.items()):
        ids = [h["metadata"]["id"] for h in index.search(queries[q], k)]
        details[q] = {"ids": ids, **metrics(ids, grades, k)}
    return {"method": "BM25", "split": split, "k": k, "documents": len(docs),
            "queries": len(details), "sha256": fingerprints,
            "means": {m: statistics.mean(r[m] for r in details.values())
                      for m in ("recall", "mrr", "ndcg")}, "details": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dataset", type=Path)
    parser.add_argument("--split", default="test", choices=["train", "dev", "test"])
    parser.add_argument("-k", type=int, default=10)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dataset, args.split, args.k), indent=2))
