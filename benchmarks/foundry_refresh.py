"""Run with python -m benchmarks.foundry_refresh from the checkout."""

import json
import random
import statistics
import time

from serviette.server.bm25 import Bm25Index
from serviette.server.incremental import IncrementalIndex


def measure():
    rng = random.Random(22)
    vocab = [f"word{i}" for i in range(500)]
    rows = [{"text": f"id{i} " + " ".join(rng.choices(vocab, k=30))} for i in range(3000)]
    state = IncrementalIndex(rows, False)
    samples = {"rebuild": [], "refresh": [], "static_query": [], "dynamic_query": []}
    for step in range(7):
        rows = rows.copy()
        for i in rng.sample(range(len(rows)), 30):
            rows[i] = {"text": f"change{step} " + rows[i]["text"]}
        start = time.perf_counter()
        ref = Bm25Index(rows, False)
        samples["rebuild"].append(time.perf_counter() - start)
        start = time.perf_counter()
        state = IncrementalIndex(rows, False, state)
        samples["refresh"].append(time.perf_counter() - start)
        if state.tokenized != 30:
            raise RuntimeError("Unexpected number of tokenized texts")
        for _ in range(20):
            query = " ".join(rng.choices(vocab, k=3))
            start = time.perf_counter()
            expected = ref.search(query, 10)
            samples["static_query"].append(time.perf_counter() - start)
            start = time.perf_counter()
            actual = state.search(query, 10)
            samples["dynamic_query"].append(time.perf_counter() - start)
            if actual != expected:
                raise RuntimeError("Rank mismatch")
    return {k + "_median_ms": round(statistics.median(v) * 1000, 4) for k, v in samples.items()}


if __name__ == "__main__":
    print(json.dumps(measure(), indent=2))
