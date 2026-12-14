# Independent evaluation and operational checks

Run from this checkout on Linux x86-64 with Python 3.12, curl, unzip and sha256sum.
The script fetches the [BEIR SciFact archive](https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip)
and [MiniLM revision 1110a24](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2/tree/1110a243fdf4706b3f48f1d95db1a4f5529b4d41).
Review the dataset and model terms before use. The downloader checks all three
files against committed SHA-256 values before opening them.

```bash
python -m venv .venv-scifact
source .venv-scifact/bin/activate
python -m pip install -r benchmarks/scifact-requirements.txt
bash benchmarks/scifact.sh > scifact.json
```

The [workflow](../.github/workflows/scifact.yml) also accepts manual runs and
archives all rankings. To evaluate BM25 alone on an extracted dataset, run
`python -m benchmarks.foundry_beir /path/to/scifact -k 10`.

## Protocol

- Score each title and abstract together as one document. Use the published test
  judgments with no parameter fitting. Macro-average recall, reciprocal rank
  (zero on a miss) and normalized discounted cumulative gain over queries with
  positive judgments. Unjudged documents receive zero gain.
- BM25 uses the server tokenizer. MiniLM uses CPU ONNX, two inference threads,
  256 tokens, masked pooling, unit normalization and exhaustive dot products.
  Documents are encoded in batches of 16. Long abstracts may lose evidence.
- Both fusion methods take ten hits per leg and apply the server's RRF with
  constant 60 and text deduplication. Adaptive weights favor lexical matches
  for digits or underscores and dense matches for other queries of seven or
  more words. Identical text can collapse distinct document IDs.
- Measure each method independently in serial order, including query encoding,
  search and fusion. QPS is the reciprocal of mean search time. Exclude
  scoring, network and LLM generation. Build times exclude input parsing and
  downloads. Dense build includes model setup. Linux peak RSS covers the whole
  process with both indexes resident. Shared-host timings vary with CPU load.

## Reliability and security

Run `python -m benchmarks.foundry_http` in the full service environment.
Eight clients query a loopback Uvicorn server while a separate process commits
40 small DuckDB snapshots. A deterministic embedder isolates the storage and
HTTP path. The test rejects mixed revisions and verifies the final deletion.
It caught revisions 2 and 3 in a single response before the fix. The rerun
served 184 requests in 11.76 s (15.64 QPS) on a shared host. This small
contention test does not establish sustained production capacity.

DuckDB reads the version while the vector connection holds the file lock.
A changed marker after a sparse scan causes vector-only fallback. Each rebuild
now costs an additional version check. A count and maximum seen_at can miss
same-count edits or timestamp collisions. Keep periodic refresh enabled.
Other backends lack a shared read transaction across both legs.

Cache tests force identical vectors for nine pairs differing in signed numbers,
percentages, comparisons, identifiers, regions and polarity. They also exercise
expiry, edited and removed sources, and an invalid cached quote. These are
controlled tests. An ambiguous question can still match an irrelevant verbatim
quote. Abstention tests stub the selector. SciFact measures source relevance,
not the correctness of generated answers.

## Deployment boundary

Use a separate service, storage, cache and credentials per trust domain. Bind
to loopback and place authentication, TLS, request size, concurrency, timeout
and rate limits at a trusted gateway. Restrict the dashboard and stats routes.
Keep evidence caching off for shared tenants. Source hashing cannot enforce
authorization. The evidence endpoint limits questions to 4096 characters and
20 hits. Enforce gateway limits on general retrieval as well.

Keep provider keys and PATHWAY_LICENSE_KEY in the environment or a secret
manager. Review outbound model calls before indexing confidential content.
The repository's Dockerfile and Compose stack are for the realtime indexing
benchmark. Validate with `docker compose -f benchmarks/realtime-data-indexing/docker-compose.yml config -q`.
The image installs dependencies from ranges. Pin a tested environment and
image digest before rollout. Monitor memory for full scans and overlapping
snapshots, and rehearse backup and restore against a separate store.

## Cache stress probe

The [MiniLM probe](../benchmarks/foundry_negatives.py) uses the same tokenizer
and weights as the retrieval benchmark. With those two files in a directory
as `tokenizer.json` and `model.onnx`, run
`python -m benchmarks.foundry_negatives /path/to/directory`.
Three of nine deliberately similar question pairs crossed the 0.985 threshold.
The guards blocked all three, including a sign change with cosine 0.9943.
[No false reuse occurred](../benchmarks/cache_negatives.json) in this small
handwritten sample. It cannot estimate the false-hit rate on real traffic.
