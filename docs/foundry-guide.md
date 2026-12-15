# RAG_Foundry — Engineering guide

Start with the [project overview](../README.md). This guide maps the repository to the engineering questions a reviewer may have. The existing Serviette package namespace is intentionally retained for import and configuration compatibility.

| Area | Source / evidence |
| --- | --- |
| Sparse search and term contributions | [bm25.py](../serviette/server/bm25.py), [sparse benchmark](foundry-sparse.md) |
| Local inspector | [foundry.py](../serviette/foundry.py) |
| Incremental index | [incremental.py](../serviette/server/incremental.py), [live retrieval](foundry-live.md) |
| Hybrid ranking | [hybrid.py](../serviette/server/hybrid.py), [ranking.py](../serviette/server/ranking.py) |
| Evidence selection | [API and citation guide](foundry-live.md) |
| Optional evidence cache | [Cache architecture](foundry-cache.md) |
| Observability | [Metrics and dashboard](foundry-monitor.md) |
| Offline retrieval evaluation | [Evaluation guide](foundry-evaluation.md) |
| External SciFact benchmark | [Recorded results](foundry-external-validation.md), [evaluator](../benchmarks/foundry_beir_hybrid.py) |
| Continuous validation | [Quality gates and load checks](foundry-validation.md), [CI workflow](../.github/workflows/foundry-sparse.yml) |

## Repository boundaries

- `serviette/`: service, indexer, accessors, frontend and Foundry extensions.
- `benchmarks/foundry_*.py`: Foundry experiment runners and reference implementations.
- `benchmarks/foundry_*_results.json`: recorded results, not synthetic marketing claims.
- `tests/test_foundry*.py`: focused regression and validation tests.
- `docs/foundry-*.md`: architecture, configuration, evaluation and trade-offs.
- `.github/workflows/`: automated checks.
- `SERVIETTE.md`, [upstream docs](README.md) and existing benchmark suites: retained foundation references.

Do not remove or relocate upstream modules solely because their name differs from the portfolio brand: they provide working application infrastructure. See [source provenance](../ATTRIBUTION.md) for the implementation boundary.

## Reproduction

Start with the standard-library-only inspector shown in the project README. Use the focused test command for Foundry regressions. For full service setup use the [service guide](../SERVIETTE.md). The independent SciFact and scalability workflow uploads reports with the actual metrics and input fingerprints. Answer faithfulness and production deployment are separate validation tasks.
