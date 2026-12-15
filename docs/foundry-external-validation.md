# External validation and snapshot churn

Download a BEIR-format dataset (for example SciFact) separately, following its
license and dataset instructions. Extract it locally, then run:

    python -m benchmarks.foundry_beir /path/to/scifact -k 10 > scifact-bm25.json
    python -m unittest discover -s tests -p 'test_foundry*.py' -v

The evaluator reports macro recall, truncated MRR and nDCG over queries with
positive judgments, per-query rankings, and input SHA-256 fingerprints. It
evaluates document-level BM25 only, not neural retrieval or generated answers.
No external dataset results are claimed until the command is actually run.
Large datasets require sufficient RAM for the in-process index.

The deterministic churn test compares incremental snapshots against fresh
BM25 indexes during edits, additions, deletions, duplicate passages and row
reordering, including readers of old snapshots. It is a correctness test,
not a throughput or memory benchmark. Both new test modules match the existing
Foundry CI discovery pattern.

Remaining validation: external dense and hybrid comparisons, independently
labelled evidence relevance and cache near misses, sustained update load with
real storage, and deployment security review. Keep the semantic cache disabled
for shared tenants until isolation and purge semantics are implemented.

## External dense/hybrid comparison and scale workflow

The external validation workflow downloads the official SciFact BEIR archive
and checks the published MD5 (archive identity, not cryptographic authenticity).
It uploads BM25 and four-method reports with dataset file SHA-256 fingerprints,
model revision, per-query document rankings and macro recall, MRR and nDCG at
k=3, 5 and 10. The same judged queries and cutoffs are used for each method.
MiniLM embeddings are normalized and processed in bounded batches; dense ranking
uses exact cosine-equivalent dot products, and fusion uses the service's existing
RRF (including text deduplication). This is an offline document retrieval
experiment, not an end-to-end production-service or generated-answer test.

Source: https://github.com/beir-cellar/beir/wiki/Datasets-available
and https://huggingface.co/datasets/BeIR/beir/blob/main/README.md.

Run locally with an extracted dataset and the dependencies of the workflow:

    python -m benchmarks.foundry_beir_hybrid /path/to/scifact --output scifact-hybrid.json
    python -m benchmarks.foundry_sparse --sizes 1000 10000 100000 > scale-results.json

Scale results report median, p95 and p99 search latency, build time and peak
Python-traced index allocations for matched synthetic queries. Ranking parity
is enforced for every query. These are serial in-process search measurements;
traced allocations are not total process RSS, and 100,000 chunks do not imply
that the live RAG server has been load-tested at that size. No latency threshold
is imposed on shared runners. Use the workflow artifacts as the evidence; no
external scores or large-corpus numbers are asserted before successful runs.

The external workflow runs on relevant pull requests and can be dispatched
manually. Do not select a fusion policy on the test set and report that same
set as independent validation of a tuned policy. Answer-level faithfulness,
multi-tenant isolation and production deployment remain separate work.

## Recorded SciFact test results (2026-12-15)

Source: [successful GitHub Actions evaluation job](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318/job/152520790166), evaluated commit `bcd778e475afb840985b520ce82b2963bca86a6b`, model revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`. The table is transcribed from the job's printed JSON (rounded to four decimals).

| Cutoff | Method | Recall | MRR | nDCG |
| --- | --- | ---: | ---: | ---: |
| 3 | BM25 | 0.6807 | 0.6167 | 0.6260 |
| 3 | MiniLM | 0.6603 | 0.5833 | 0.5967 |
| 3 | Equal-weight hybrid | 0.7119 | 0.6250 | 0.6437 |
| 3 | Adaptive hybrid | 0.6727 | 0.6078 | 0.6179 |
| 5 | BM25 | 0.7209 | 0.6257 | 0.6427 |
| 5 | MiniLM | 0.7379 | 0.5997 | 0.6293 |
| 5 | Equal-weight hybrid | 0.7596 | 0.6444 | 0.6699 |
| 5 | Adaptive hybrid | 0.7338 | 0.6330 | 0.6512 |
| 10 | BM25 | 0.7816 | 0.6340 | 0.6646 |
| 10 | MiniLM | 0.7833 | 0.6047 | 0.6451 |
| 10 | Equal-weight hybrid | 0.8377 | 0.6454 | 0.6905 |
| 10 | Adaptive hybrid | 0.8021 | 0.6387 | 0.6751 |

Equal-weight fusion leads all three metrics at all three cutoffs. At k=10, recall improves by 5.61 percentage points over BM25, and 5.43 points over MiniLM. Adaptive weighting does not outperform equal weighting on this independent test set. Retain the equal-weight default when hybrid search is enabled; do not tune weights on these test judgments. This is one dataset and one encoder, not a universal superiority claim.

The [scale job](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318/job/152520789472) also completed successfully, enforcing ranking parity at 1,000, 10,000 and 100,000 synthetic chunks. Its numerical timing results are in the [scale artifact](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318/artifacts/16879316089); the job log does not print them. The [SciFact artifact](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318/artifacts/16880180740) contains detailed rankings and fingerprints. Artifacts are subject to GitHub retention; this table preserves the observed aggregate scores.
