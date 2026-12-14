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
