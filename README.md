<div align="center">

<img src="docs/assets/foundry-banner.svg" alt="RAG Foundry — explainable retrieval infrastructure" width="100%">

[![Foundry CI](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/workflows/foundry-sparse.yml/badge.svg)](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/workflows/foundry-sparse.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![MIT License](https://img.shields.io/badge/License-MIT-2D9D85)](LICENSE)
[![SciFact benchmark](https://img.shields.io/badge/Evaluation-SciFact-236B8E)](docs/foundry-external-validation.md)

**[Quickstart](#quickstart) · [Architecture](#architecture) · [Results](#measured-results) · [Source map](#repository-guide) · [Validation](#reproduce-the-results)**

</div>

## Overview

RAG_Foundry is an independently maintained retrieval engineering project focused on **explainable search, changing document collections, evidence-grounded responses and measurable retrieval quality**. It extends the MIT-licensed [Pathway Serviette](https://github.com/pathwaycom/serviette) service with Foundry-specific indexing, evidence and evaluation capabilities.

**Maintainer:** [Pushkkal Gupta](https://github.com/pushkkal0201-bit) · AI engineering / retrieval systems

### Engineering highlights

| Capability | Implementation |
| --- | --- |
| Explainable sparse retrieval | Inverted BM25 index with per-term score contributions |
| Hybrid ranking | Dense and sparse candidates combined by reciprocal rank fusion; optional adaptive weights |
| Incremental indexing | Copy-on-write posting updates with snapshot-safe readers |
| Evidence verification | Verbatim source excerpts and character offsets; optional revalidated cache |
| Observability | Retrieval latency, error, citation and cache metrics |
| Reproducible validation | SciFact, MiniLM, synthetic scale tests, regression checks and EvalGate integration |

## Measured results

### Independent retrieval evaluation

Recorded on the **SciFact test set** using the same judged queries across methods. Higher is better.

| Method | Recall@3 | Recall@5 | Recall@10 | nDCG@10 |
| --- | ---: | ---: | ---: | ---: |
| BM25 | 68.07% | 72.09% | 78.16% | 0.665 |
| MiniLM | 66.03% | 73.79% | 78.33% | 0.645 |
| **Equal-weight hybrid** | **71.19%** | **75.96%** | **83.77%** | **0.691** |
| Adaptive hybrid | 67.27% | 73.38% | 80.21% | 0.675 |

Equal-weight fusion leads all three recorded metrics at k=3, 5 and 10. Its Recall@10 is **5.61 percentage points above BM25**. The equal-weight policy remains the default when hybrid retrieval is enabled.

[Full metrics and methodology](docs/foundry-external-validation.md#recorded-scifact-test-results-2026-12-15) · [Successful evaluation run](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318)

### Sparse index performance

| Synthetic query type (10,000 chunks) | Median speedup over scan |
| --- | ---: |
| Rare term | **600.47×** |
| Mixed terms | 13.49× |
| Common terms | 7.85× |

Rare-term search went from approximately 8.03 ms to 0.013 ms, with higher cold-build time and traced allocations. Ranking parity also passed at **100,000 synthetic chunks**. These measurements concern keyword search, not end-to-end RAG latency.

[Raw 10k results](benchmarks/foundry_results.json) · [Sparse benchmark methodology](docs/foundry-sparse.md) · [Scale validation](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49538410318/job/152520789472)

## Architecture

```mermaid
flowchart LR
    D[Document collection] --> I[Service indexer]
    I --> V[Vector store]
    I --> B[BM25 snapshot]
    Q[Query] --> V
    Q --> B
    V --> F[Rank fusion]
    B --> F
    F --> E[Evidence selection]
    E --> C[Verified excerpts]
    E -. optional .-> K[Evidence cache]
    K -. revalidation .-> E
```

The diagram shows the conceptual live retrieval path. Hybrid ranking, incremental indexing, caching and monitoring are configuration-dependent. The local inspector works independently of the full service.

## Quickstart

### Run the local retrieval inspector

Python 3.10+ is sufficient; no API key, model or database is needed for this example.

```bash
git clone https://github.com/pushkkal0201-bit/RAG_Foundry.git
cd RAG_Foundry
python -m serviette.foundry "129 EUR" -k 1
```

The inspector returns a ranked passage, source location and BM25 term contributions. In the bundled example, the best match begins at [pricing.md, line 5](serviette/demo/corpus/pricing.md#L5).

```bash
python -m serviette.foundry "refund deadline" --corpus ./documents -k 5
```

The inspector reads UTF-8 Markdown and text files, splits them on blank lines, and builds an in-memory index per invocation. Scores represent lexical relevance, not factual confidence.

### Run the full service

Install this checkout rather than the upstream published package:

```bash
python -m pip install -e ".[local]"
```

Follow the [full service setup](SERVIETTE.md) for configuration, credentials and launch commands. The existing `serviette` command and imports are maintained for compatibility; the local inspector is also available as `rag-foundry`.

See [live retrieval and citations](docs/foundry-live.md) for hybrid settings and the evidence endpoint, and [observability](docs/foundry-monitor.md) for the local monitoring dashboard. The evidence endpoint validates source excerpts rather than asserting generated-answer correctness.

## Repository guide

```text
RAG_Foundry/
├── serviette/               # Service and Foundry extensions
│   ├── foundry.py           # Local retrieval inspector
│   └── server/              # BM25, snapshots, fusion, evidence
├── benchmarks/              # Reproducible experiments and results
├── tests/                   # Regression and integration tests
├── docs/                    # Engineering guides and visual assets
├── scripts/                 # Validation utilities
├── .github/workflows/       # Automated CI and evaluation
├── ATTRIBUTION.md           # Source provenance
└── pyproject.toml           # Packaging and dependencies
```

| Explore | Start here |
| --- | --- |
| Sparse ranking and index design | [bm25.py](serviette/server/bm25.py) · [incremental.py](serviette/server/incremental.py) |
| Hybrid fusion | [hybrid.py](serviette/server/hybrid.py) · [ranking.py](serviette/server/ranking.py) |
| Neural and external validation | [SciFact evaluator](benchmarks/foundry_beir_hybrid.py) · [MiniLM runner](benchmarks/foundry_minilm.py) |
| Engineering documentation | [Source and documentation map](docs/foundry-guide.md) |
| Tests and quality gates | [Regression suite](tests/) · [Validation guide](docs/foundry-validation.md) |

## Reproduce the results

```bash
python -m pip install typing_extensions fastapi "pydantic>=2" httpx pyyaml
python -m unittest discover -s tests -p "test_foundry*.py" -v
python -m benchmarks.foundry_sparse --sizes 1000 10000 100000
```

For external dataset experiments, obtain the dataset and install the neural dependencies listed in the [external validation workflow](.github/workflows/foundry-external.yml).

```bash
python -m benchmarks.foundry_beir_hybrid /path/to/scifact --output scifact-hybrid.json
```

The reports capture dataset fingerprints, model revision, per-query rankings and aggregate metrics. The [evaluation guide](docs/foundry-evaluation.md) and [external report](docs/foundry-external-validation.md) describe methodology and trade-offs.

## Limitations and next steps

- Verbatim source matching does not establish generated-answer faithfulness.
- Incremental indexing still reads current corpus rows; the cache is intended for trusted single-tenant use and defaults to off.
- Independent replication on more datasets, end-to-end latency measurement and production deployment remain open.

## License and provenance

MIT-licensed derivative of Pathway Serviette, with Foundry-specific engineering extensions developed with AI assistance. See [ATTRIBUTION.md](ATTRIBUTION.md) for source boundaries and [LICENSE](LICENSE) for the preserved copyright notice.

---

<div align="center">

**RAG_Foundry** · Maintained by [Pushkkal Gupta](https://github.com/pushkkal0201-bit)

[Report an issue](https://github.com/pushkkal0201-bit/RAG_Foundry/issues) · [Contributing](CONTRIBUTING.md) · [Engineering guide](docs/foundry-guide.md)

</div>
