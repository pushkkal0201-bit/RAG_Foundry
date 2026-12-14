"""Run from the repository root with python -m benchmarks.foundry_sparse."""

import json
import platform
import random
import statistics
import time
import tracemalloc

from benchmarks.foundry_scan_reference import Bm25Index as Scan
from serviette.server.bm25 import Bm25Index


def measure(index, query):
    start = time.perf_counter_ns()
    result = index.search(query, 10)
    return result, (time.perf_counter_ns() - start) / 1e6


def run(n):
    rng = random.Random(2026)
    vocab = [f"term{i}" for i in range(1000)]
    hits = [
        {"id": i, "text": f"shared ticket{i} " + " ".join(rng.choices(vocab, k=30))}
        for i in range(n)
    ]
    report = {"chunks": n}
    indexes = []
    for label, cls in (("scan", Scan), ("inverted", Bm25Index)):
        start = time.perf_counter()
        indexes.append(cls(hits, False))
        build = time.perf_counter() - start
        tracemalloc.start()
        copy = cls(hits, False)
        peak = tracemalloc.get_traced_memory()[1]
        tracemalloc.stop()
        del copy
        report[label] = {"build_ms": round(build * 1000, 2), "peak_MiB": round(peak / 2**20, 2)}
    for group, queries in {
        "rare": [f"ticket{rng.randrange(n)}" for _ in range(31)],
        "mixed": [" ".join(rng.choices(vocab, k=3)) for _ in range(31)],
        "common": ["shared"] * 31,
    }.items():
        times = [[], []]
        for i, query in enumerate(queries):
            answers = []
            for j in (i % 2, 1 - i % 2):
                answer, elapsed = measure(indexes[j], query)
                answers.append(answer)
                if i:
                    times[j].append(elapsed)
            if answers[0] != answers[1]:
                raise RuntimeError(f"Ranking mismatch for {query}")
        a, b = map(statistics.median, times)
        report[group] = {"scan_ms": round(a, 6), "inverted_ms": round(b, 6),
                         "speedup": round(a / b, 2)}
    return report


if __name__ == "__main__":
    print(json.dumps({"python": platform.python_version(), "machine": platform.machine(),
                      "runs": [run(n) for n in (1000, 10000)]}, indent=2))
