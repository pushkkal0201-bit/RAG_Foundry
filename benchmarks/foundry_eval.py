"""Offline passage evaluation using the service's BM25 and fusion functions."""

import argparse
import json
import math
import statistics
from collections import Counter
from pathlib import Path

from serviette.foundry import passages
from serviette.server.bm25 import Bm25Index
from serviette.server.hybrid import fusion_weights
from serviette.server.ranking import rrf_merge

ROOT = Path(__file__).resolve().parents[1]
CORPUS = ROOT / "serviette/demo/corpus"
LABELS = ROOT / "benchmarks/foundry_queries.json"


def metrics(ids, grades, k):
    if k < 1 or not grades or any(type(g) is not int or not 1 <= g <= 3 for g in grades.values()):
        raise ValueError("Expected positive k and relevance grades 1 to 3")
    ranked = list(dict.fromkeys(ids))[:k]
    gains = [grades.get(key, 0) for key in ranked]
    relevant = [rank for rank, g in enumerate(gains, 1) if g]

    def dcg(values):
        return sum((2**g - 1) / math.log2(rank + 1) for rank, g in enumerate(values, 1))

    ideal = sorted(grades.values(), reverse=True)[:k]
    return {"recall": len(relevant) / len(grades),
            "mrr": 1 / relevant[0] if relevant else 0.0,
            "ndcg": dcg(gains) / dcg(ideal)}


def trigram_search(docs):
    """Small deterministic lexical vector baseline for offline testing."""
    def grams(text):
        text = " ".join(text.casefold().split())
        return Counter(text[i:i + 3] for i in range(len(text) - 2))

    counts = [grams(d["text"]) for d in docs]
    df = Counter(t for c in counts for t in c)

    def normalize(c):
        weights = {t: n * (1 + math.log((1 + len(docs)) / (1 + df[t]))) for t, n in c.items()}
        norm = math.sqrt(sum(w*w for w in weights.values()))
        return {t: w / norm for t, w in weights.items()}

    vectors = list(map(normalize, counts))

    def search(query):
        q = normalize(grams(query))
        scores = [sum(w * vec.get(t, 0) for t, w in q.items()) for vec in vectors]
        return [docs[i] for i in sorted(range(len(docs)), key=lambda i: -scores[i]) if scores[i]]
    return search


def evaluate(corpus, labels, k=3, external=None):
    docs = {}
    for hit in passages(corpus):
        meta = hit["metadata"]
        key = f"{meta['path']}:{meta['line']}"
        docs[key] = dict(hit, key=key)
    if not docs or not labels or k < 1:
        raise ValueError("Need a corpus, labelled queries and a positive cutoff")
    if external is not None and set(external) != set(labels):
        raise ValueError("Supply vector rankings for exactly the labelled queries")
    vector = trigram_search(list(docs.values())) if external is None else None
    index = Bm25Index(list(docs.values()), False)
    details = {}
    for query, grades in labels.items():
        if not query.strip() or not isinstance(grades, dict) or grades.keys() - docs.keys():
            raise ValueError(f"Invalid query or missing labelled passage for {query}")
        if external is None:
            v = vector(query)[:k]
        else:
            ids = external[query]
            if (not isinstance(ids, list) or any(not isinstance(i, str) or i not in docs for i in ids)
                    or len(ids) != len(set(ids))):
                raise ValueError(f"Invalid vector ranking for {query}")
            v = [docs[i] for i in ids[:k]]
        sparse = index.search(query, k)
        weights = fusion_weights(query)
        ranks = {"bm25": sparse, "vector": v,
                 "fixed": rrf_merge([v, sparse], k) if sparse else v,
                 "adaptive": rrf_merge([v, sparse], k, weights=weights) if sparse else v}
        row = {"weights": weights}
        for name, hits in ranks.items():
            ids = [h["key"] for h in hits]
            row[name] = {"ids": ids, **metrics(ids, grades, k)}
        details[query] = row
    means = {name: {m: round(statistics.mean(r[name][m] for r in details.values()), 6)
                    for m in ("recall", "mrr", "ndcg")}
             for name in ("bm25", "vector", "fixed", "adaptive")}
    changes = Counter()
    for row in details.values():
        diff = row["adaptive"]["ndcg"] - row["fixed"]["ndcg"]
        changes["win" if diff > 0 else "loss" if diff < 0 else "tie"] += 1
    return {"k": k, "queries": len(labels), "passages": len(docs),
            "vector_source": "external" if external is not None else "character trigram TF-IDF",
            "means": means, "adaptive_vs_fixed_ndcg": dict(changes), "details": details}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=CORPUS)
    parser.add_argument("--labels", type=Path, default=LABELS)
    parser.add_argument("--rankings", type=Path)
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    external = json.loads(args.rankings.read_text(encoding="utf-8")) if args.rankings else None
    result = evaluate(args.corpus, json.loads(args.labels.read_text(encoding="utf-8")),
                      args.k, external)
    print(json.dumps(result, indent=2))
