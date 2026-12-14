"""Check offline retrieval quality against the reviewed baseline via EvalGate."""

import argparse
import json
import math
import sys
from pathlib import Path

import httpx

from benchmarks.foundry_eval import CORPUS, LABELS, evaluate

BASELINE = LABELS.with_name("foundry_eval_results.json")


def compare(client, baseline, report, method, tolerance):
    if not math.isfinite(tolerance) or not 0 <= tolerance <= 1:
        raise ValueError("Tolerance must be in [0, 1]")
    for field in ("k", "queries", "passages", "vector_source"):
        if baseline[field] != report[field]:
            raise ValueError(f"Incompatible benchmark field {field}")
    results = {}
    for metric in ("recall", "mrr", "ndcg"):
        old, new = (r["means"][method][metric] for r in (baseline, report))
        if not all(type(x) in (float, int) and 0 <= x <= 1 for x in (old, new)):
            raise ValueError("Invalid retrieval metric")
        payload = {"baseline": old, "candidate": new, "tolerance": tolerance}
        reply = client.post("/v1/regression", json=payload).raise_for_status().json()
        if (not isinstance(reply, dict) or type(reply.get("passed")) is not bool
                or type(reply.get("delta")) not in (float, int)
                or not math.isclose(reply["delta"], new - old, abs_tol=1e-9)
                or reply["passed"] != (new + tolerance >= old)):
            raise ValueError("Unexpected EvalGate regression response")
        results[metric] = {**payload, "passed": reply["passed"], "delta": reply["delta"]}
    return {"method": method, "k": report["k"], "metrics": results,
            "passed": all(m["passed"] for m in results.values())}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default="http://127.0.0.1:8011")
    parser.add_argument("--baseline", type=Path, default=BASELINE)
    parser.add_argument("--method", choices=["adaptive", "fixed", "bm25", "vector"],
                        default="adaptive")
    parser.add_argument("--tolerance", type=float, default=0.0)
    parser.add_argument("-k", type=int, default=3)
    args = parser.parse_args()
    try:
        records = json.loads(args.baseline.read_text(encoding="utf-8"))
        matches = [r for r in records if r["k"] == args.k]
        if len(matches) != 1:
            raise ValueError("Expected one baseline for selected cutoff")
        report = evaluate(CORPUS, json.loads(LABELS.read_text(encoding="utf-8")), args.k)
        with httpx.Client(base_url=args.url, trust_env=False, timeout=5) as client:
            result = compare(client, matches[0], report, args.method, args.tolerance)
    except (httpx.HTTPError, OSError, KeyError, TypeError, ValueError) as exc:
        print(f"Gate could not run: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2))
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
