# RAG_Foundry v1.0.0 — proposed release notes

This candidate extends the MIT-licensed Serviette service with explainable
BM25 retrieval, optional incremental snapshots and adaptive fusion, verified
extractive citations, a worker-local evidence cache and a retrieval monitor.

## Validation highlights

- Compare BM25, MiniLM and both fusion strategies on SciFact with pinned
  inputs and downloadable per-query rankings. Equal-weight RRF achieved
  0.8377 Recall@10 and 0.6905 nDCG@10 on the published test split.
- Keep DuckDB hybrid results on the revision observed by the vector read.
  Fall back to vector results when a refresh encounters a changed marker.
- Separate cache scopes for signed numbers, comparisons, identifiers and
  polarity changes. Every reused quote is checked against fresh retrieval.

## Upgrade and release conditions

Existing Serviette commands remain available. Incremental refresh, adaptive
fusion and evidence caching are opt-in. Keep the cache disabled across trust
boundaries. Review the [deployment notes](foundry-external-validation.md).
No schema migration is introduced by this validation PR.

This is a draft. The package retains its upstream version. Complete licensed
engine and database validation, review package naming and versioning and
obtain maintainer approval before tagging or publishing.
