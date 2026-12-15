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
