"""Probe default evidence-cache reuse on hand-written MiniLM near misses."""

import json
import sys
from pathlib import Path
from types import SimpleNamespace

from benchmarks.scifact import encoder
from serviette.config.schema import EvidenceCacheConfig
from serviette.server.semantic_cache import EvidenceCache, make_key

PAIRS = [
    ("price 49 EUR", "price 59 EUR"),
    ("temperature -5", "temperature 5"),
    ("limit <5", "limit >5"),
    ("region EU", "region US"),
    ("SKU-RED", "SKU-BLUE"),
    ("include discount", "exclude discount"),
    ("allowed", "not allowed"),
    ("access enabled", "access disabled"),
    ("Team", "Starter"),
]


def probe(encode):
    source = SimpleNamespace(text="Shared support policy", metadata={"revision": 1})
    rows = []
    for left, right in PAIRS:
        cache = EvidenceCache(EvidenceCacheConfig())
        questions = [
            f"What does the support policy say about {term} for the monthly subscription on my current account?"
            for term in (left, right)
        ]
        vectors = encode(questions)
        first, second = [
            make_key(q, v, [source], 1) for q, v in zip(questions, vectors, strict=True)
        ]
        cache.store(first, "cached")
        rows.append(
            {
                "terms": [left, right],
                "cosine": float(vectors[0] @ vectors[1]),
                "above_threshold": bool(vectors[0] @ vectors[1] >= cache.config.min_similarity),
                "false_hit": cache.lookup(second) is not None,
            }
        )
    return rows


if __name__ == "__main__":
    print(json.dumps(probe(encoder(Path(sys.argv[1]))), indent=2))
