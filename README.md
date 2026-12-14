# RAG_Foundry

**Explainable retrieval infrastructure for document-grounded AI.**

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](https://www.python.org/)
[![Foundry CI](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/workflows/foundry-sparse.yml/badge.svg)](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/workflows/foundry-sparse.yml)

RAG_Foundry extends [Pathway Serviette](https://github.com/pathwaycom/serviette) with explainable sparse retrieval, optional adaptive hybrid ranking, incremental indexing, evidence caching and reproducible evaluation.

[Quickstart](#try-it-in-a-minute) · [Architecture](#architecture) · [Benchmarks](#performance) · [Testing](#verify-locally) · [Provenance](#full-rag-service-and-provenance)

## Architecture

```mermaid
flowchart LR
    D[Documents] --> I[Serviette indexer]
    I --> V[Vector store]
    V -->|versioned scan| B[BM25 snapshot]
    Q[Query] --> V
    Q --> B
    V --> F[Rank fusion]
    B --> F
    F --> E[Evidence selection]
    E --> C[Verified excerpts]
    E -. optional .-> K[Evidence cache]
    K -. revalidated .-> E
```

Conceptual live retrieval flow; hybrid ranking and caching depend on configuration. The local inspector runs independently.

## Performance

### SciFact retrieval at K = 10

**Equal-weight fusion ranked highest on all three quality metrics.** It retrieved
5.61 percentage points more relevant documents on average than BM25. Its
median query took 10.03 ms versus 2.85 ms for BM25. The adaptive heuristic
remains opt-in.

| Method | Recall | MRR | nDCG | p50 ms | p95 ms | Serial QPS |
|---|---:|---:|---:|---:|---:|---:|
| BM25 | 0.7816 | 0.6340 | 0.6646 | 2.85 | 6.03 | 325.2 |
| MiniLM | 0.7833 | 0.6047 | 0.6451 | 5.49 | 8.60 | 172.5 |
| **Equal-weight RRF** | **0.8377** | **0.6454** | **0.6905** | 10.03 | 16.89 | 95.2 |
| Adaptive RRF | 0.8021 | 0.6387 | 0.6751 | 10.38 | 17.68 | 92.2 |

```mermaid
xychart-beta
    title "SciFact recall at 10"
    x-axis ["BM25", "MiniLM", "Equal RRF", "Adaptive RRF"]
    y-axis "Recall" 0 --> 1
    bar [0.7816, 0.7833, 0.8377, 0.8021]
```

[Recorded run](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49393277811) · [Full rankings](benchmarks/scifact_results.json) · [Reproduce](#independent-evaluation)

The untouched BEIR SciFact test split covers 300 judged queries over 5,183
documents. The CPU runner reported AMD EPYC 9V74. Building BM25 took 1.20 s
and MiniLM encoding plus setup took 226.23 s. Peak process RSS was 579.24 MiB.
Timing includes query encoding where applicable and excludes HTTP and generation.

### Synthetic keyword benchmark

Recorded warm keyword search on 10,000 synthetic chunks:

| Query type | Speedup over scan |
|---|---:|
| Rare term | **600.47×** |
| Mixed terms | **13.49×** |
| Common terms | **7.85×** |

Rare-term latency: approximately 8.03 ms → 0.013 ms. Index build time increased from about 314 ms to 862 ms and peak Python allocations from 23.73 to 29.65 MiB. These are keyword microbenchmarks, not end-to-end RAG latency. [Raw results](benchmarks/foundry_results.json) · [Methodology](docs/foundry-sparse.md)

## Capabilities

| Component | Purpose |
|---|---|
| Inverted BM25 | Fast keyword ranking and term-level explanations |
| Hybrid retrieval | Combine sparse and dense rankings |
| Incremental snapshots | Reuse unchanged term postings |
| Evidence endpoint | Return verbatim source excerpts and offsets |
| Optional cache | Reuse quote selections with source revalidation |
| Evaluation and CI | Measure ranking quality and detect regressions |

## Try it in a minute

From this checkout with Python 3.10 or newer, run the following command. The inspector uses only the standard library and bundled Markdown files. No model, API key or database is needed.

```bash
python -m serviette.foundry "129 EUR" -k 1
```

The best match starts at [pricing.md, line 5](serviette/demo/corpus/pricing.md#L5). The JSON includes the actual passage, its source location and the terms contributing to the score.

| Query term | BM25 contribution |
|---|---:|
| 129 | 1.748 |
| eur | 2.741 |
| **Total** | **4.489** |

Scores express lexical relevance within this corpus. They do not measure factual confidence. To inspect your own UTF-8 Markdown and text files, point the command at a directory.

```bash
python -m serviette.foundry "refund deadline" --corpus ./documents -k 5
```

The command splits files on blank lines, indexes them in memory and prints the top passages. Each invocation rebuilds the index. After a package install the same command is available as `rag-foundry`.

## Live retrieval and citations

- Enable `hybrid_incremental` for copy-on-write keyword updates on changing corpora.
- Enable `hybrid_adaptive` to vary the balance between keyword and vector ranks by query.
- Use `POST /api/v1/rag/evidence` to return only excerpts matched verbatim against retrieved text, with source numbers and character offsets.

See the [configuration, measured trade-offs and API examples](docs/foundry-live.md). Both retrieval flags default to off. The existing chat route remains available.

### Start the full service

Use Python 3.12 in a virtual environment. The demo downloads a local embedding
model on first use. Configure a real LLM for evidence selection. For an existing
store, use [the configuration example](docs/foundry-live.md) and run
`serviette up --config config.yaml` in place of the demo.

```bash
python -m pip install -e ".[dev,local]"
serviette demo
```

In a second terminal, query the local API.

```bash
curl -fsS http://127.0.0.1:8989/api/v1/retrieve -H 'Content-Type: application/json' -d '{"query":"Team plan price","k":3}'
curl -fsS http://127.0.0.1:8989/api/v1/rag/evidence -H 'Content-Type: application/json' -d '{"query":"What does the Team plan cost?","k":3}'
```

Read the [deployment boundaries](docs/foundry-external-validation.md#deployment-boundary)
before exposing the service. The included Compose stack is a benchmark fixture.

## Where the changes live

- [Index and score explanations](serviette/server/bm25.py) store term contributions by matching row. The existing [hybrid search](serviette/server/hybrid.py) uses the index when its keyword leg is enabled. Only the inspector requests explanations.
- [Local inspector](serviette/foundry.py) records relative file paths and one-based starting lines. It runs independently of the full chat service.
- [Benchmarks and design](docs/foundry-sparse.md) compare warm keyword searches, index build time and peak Python allocations. The new index trades higher build cost for faster repeated lookups.
- [Regression tests](tests/test_foundry_sparse.py) check ranking parity, tie order, cache invalidation and term attribution.

### Optional semantic cache

The [evidence cache](docs/foundry-cache.md) reuses verified quote selections across similar questions when the retrieved source snapshot matches. Retrieval still runs on every request. The cache defaults to off.

## Retrieval monitor

Set `server.observability: true` in the server configuration and restart. Open [the local dashboard](http://127.0.0.1:8989/observability) to see traffic, latency, HTTP errors, citation outcomes and cache usage. [Metric definitions and setup](docs/foundry-monitor.md).

![Dashboard with two simulated evidence requests](docs/assets/foundry-1280.png)

[Mobile view](docs/assets/foundry-375.png) · [Browser test run](https://github.com/pushkkal0201-bit/RAG_Foundry/actions/runs/49388231872) with stubbed retrieval and generation.

## Retrieval evaluation

Run `python -m benchmarks.foundry_eval -k 3` after installing the test dependency below. [Compare BM25, trigram vectors and two fusion policies](docs/foundry-evaluation.md) on 24 labelled questions or supply external rankings. Adaptive and equal weights tied on all three metrics at k=3.

## Quality gates and load checks

[Run the EvalGate integration and local HTTP benchmark](docs/foundry-validation.md). The gate compares retrieval metrics at two cutoffs. The benchmark checks top-five result counts and first-place accuracy under concurrency.

## Neural retrieval validation

The focused workflow runs `python -m benchmarks.foundry_minilm` with the CPU ONNX version of all-MiniLM-L6-v2. It embeds the demo passages and queries, writes a temporary DuckDB index and compares the hybrid accessor with the evaluator at k=3 and k=5. The minilm-results artifact includes the model revision and per-query rankings. This tests retrieval only. See the [workflow](.github/workflows/foundry-sparse.yml) for dependencies.

[Recorded MiniLM results](benchmarks/foundry_minilm_results.json) on 24 demo questions and 18 passages

| Fusion | Recall@3 | nDCG@3 | Recall@5 | nDCG@5 |
|---|---:|---:|---:|---:|
| Equal weights | 0.9583 | 0.9509 | 1.0000 | 0.9761 |
| Adaptive | 0.9792 | 0.9670 | 0.9792 | 0.9662 |

The better policy depended on the cutoff. Equal weights also led on the independent SciFact comparison above. These neural results are separate from the offline trigram baseline used for the EvalGate check.

## Verify locally

```bash
python -m pip install typing_extensions fastapi "pydantic>=2" httpx pyyaml
python -m unittest discover -s tests -p "test_foundry*.py" -v
python -m benchmarks.foundry_sparse
```

The [recorded results](benchmarks/foundry_results.json) cover synthetic keyword queries. Full server performance depends on the vector store, model and refresh schedule.

## Independent evaluation

Use a locally downloaded BEIR-format dataset such as SciFact:

```bash
python -m benchmarks.foundry_beir /path/to/scifact -k 10
```

To reproduce all four methods on Linux with Python 3.12, run

```bash
python -m pip install -r benchmarks/scifact-requirements.txt
bash benchmarks/scifact.sh > scifact.json
```

The [protocol and operational checks](docs/foundry-external-validation.md) cover
input hashes, measurement boundaries and a real DuckDB concurrency regression.
For the full service environment, run `python -m pytest -m "not slow and not integration"`
and `python -m benchmarks.foundry_http`. Engine and integration tests require
additional dependencies, service access and a configured Pathway license.

## Limitations

- Demo neural results are based on only 24 questions and 18 passages.
- Verbatim evidence checks do not guarantee answer relevance or completeness.
- Incremental snapshots still require fetching the current corpus rows.
- Semantic caching is intended for trusted single-tenant use and is disabled by default.
- Production-scale load, tenant isolation and independently judged answer quality remain open.

## Full RAG service and provenance

The server, indexer, database integrations, chat UI and original demo corpus come from Serviette. Read the [preserved service guide](SERVIETTE.md) for configuration and architecture. Its published package links point to upstream releases. To use these changes with the full service, install this checkout with `python -m pip install -e ".[dev,local]"`. The existing `serviette` command and imports remain compatible. The default chat title is RAG_Foundry and can be overridden with `frontend.title`.

The Foundry extensions were developed with AI assistance. See the [MIT licence and copyright notice](LICENSE) and [base revision](https://github.com/pushkkal0201-bit/RAG_Foundry/tree/d74d892d7e8a5a672fefe3d916355f04e0742de8).
