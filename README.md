# RAG_Foundry

Inspect how a keyword search ranks passages, down to the score contributed by each term. RAG_Foundry extends [Pathway Serviette](https://github.com/pathwaycom/serviette) with an inverted BM25 index, a local retrieval inspector and a reproducible comparison with the original scorer.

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

## Where the changes live

- [Index and score explanations](serviette/server/bm25.py) store term contributions by matching row. The existing [hybrid search](serviette/server/hybrid.py) uses the index when its keyword leg is enabled. Only the inspector requests explanations.
- [Local inspector](serviette/foundry.py) records relative file paths and one-based starting lines. It runs independently of the full chat service.
- [Benchmarks and design](docs/foundry-sparse.md) compare warm keyword searches, index build time and peak Python allocations. The new index trades higher build cost for faster repeated lookups.
- [Regression tests](tests/test_foundry_sparse.py) check ranking parity, tie order, cache invalidation and term attribution.

### Optional semantic cache

The [evidence cache](docs/foundry-cache.md) reuses verified quote selections across similar questions when the retrieved source snapshot matches. Retrieval still runs on every request. The cache defaults to off.

## Retrieval monitor

Set `server.observability: true` in the server configuration and restart. Open [the local dashboard](http://127.0.0.1:8989/observability) to see traffic, latency, HTTP errors, citation outcomes and cache usage. [Metric definitions and setup](docs/foundry-monitor.md).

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

The better policy depended on the cutoff. Keep equal weights as the default pending validation on a larger independent corpus. These neural results are separate from the offline trigram baseline used for the EvalGate check.

## Verify locally

```bash
python -m pip install typing_extensions fastapi "pydantic>=2" httpx pyyaml
python -m unittest discover -s tests -p "test_foundry*.py" -v
python -m benchmarks.foundry_sparse
```

The [recorded results](benchmarks/foundry_results.json) cover synthetic keyword queries. Full server performance depends on the vector store, model and refresh schedule.

## Full RAG service and provenance

The server, indexer, database integrations, chat UI and original demo corpus come from Serviette. Read the [preserved service guide](SERVIETTE.md) for configuration and architecture. Its published package links point to upstream releases. To use these changes with the full service, install this checkout with `python -m pip install -e ".[dev,local]"`. The existing `serviette` command and imports remain compatible. The default chat title is RAG_Foundry and can be overridden with `frontend.title`.

The Foundry extensions were developed with AI assistance. See the [MIT licence and copyright notice](LICENSE) and [base revision](https://github.com/pushkkal0201-bit/RAG_Foundry/tree/d74d892d7e8a5a672fefe3d916355f04e0742de8).
