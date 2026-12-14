# Retrieval quality and local load checks

## EvalGate

The [workflow](../.github/workflows/foundry-sparse.yml) starts [EvalGate at a pinned revision](https://github.com/pushkkal0201-bit/EvalGate/tree/4a5441cdd32101b1889698399bbe150ddb8e7caa/p0) on the runner. It compares freshly evaluated adaptive retrieval scores with [reviewed scores](../benchmarks/foundry_eval_results.json) at k=3 and k=5. It also raises the expected recall to 1.0 in a temporary file and requires the gate to reject that run.

For a local run, install the pinned service's p0/requirements.txt in its own environment. In its p0 directory run `python -m uvicorn main:app --host 127.0.0.1 --port 8011`. In the RAG_Foundry checkout use Python 3.12 with httpx and typing_extensions installed.

```bash
python -m benchmarks.foundry_gate -k 3
python -m benchmarks.foundry_gate -k 5
```

Only baseline, candidate and absolute tolerance numbers go to POST /v1/regression. All three macro metrics must pass. Exit 0 means pass, 1 means regression, 2 means configuration or service failure. The default tolerance is zero. A tolerance of 0.01 allows one percentage point. The separate snapshot test still requires exact reproduction. Review changes to labels, corpus and baseline together. Matching counts alone cannot guarantee identical datasets. This is a deterministic regression check on the small [demo evaluation](foundry-evaluation.md), with no statistical significance claim.

## HTTP load exercise

Use the [focused test dependencies](foundry-live.md) plus uvicorn. Run `python -m benchmarks.foundry_load` from the project root. The script creates its own local server on an ephemeral loopback port. It accepts no remote target and shuts down after the run.

One Uvicorn worker processes real HTTP requests to /api/v1/retrieve. The fixture supplies 1,000 synthetic ticket chunks, local hashed token vectors, brute-force vector scoring and the server's incremental BM25 and adaptive fusion. No external database, neural model, generation or provider is involved. The client shares the worker's Python process. Ten warm-up requests precede three closed-loop runs of 120 requests each. Each checks HTTP success, five results and the expected first ticket. The server request counter must also agree. Latencies measure client wall time through response validation. The run fails on request or correctness errors.

| Clients | Successful requests/s | p50 ms | p95 ms | p99 ms | Failures |
|---:|---:|---:|---:|---:|---:|
| 1 | 20.03 | 48.58 | 55.31 | 63.71 | 0 |
| 4 | 71.95 | 52.50 | 71.17 | 85.99 | 0 |
| 12 | 74.20 | 95.28 | 315.25 | 425.26 | 0 |

[Recorded local run](../benchmarks/foundry_load_results.json). Throughput grew only 3.1% from four to twelve clients while p95 rose over fourfold. Four clients offered a better trade-off in this fixture. The short runs and shared process make these figures unsuitable for production sizing. Before choosing a production limit, repeat on isolated staging infrastructure with representative traffic, real storage and inference, and sustained concurrent updates.
