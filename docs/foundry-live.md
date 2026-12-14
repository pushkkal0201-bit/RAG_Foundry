# Updating retrieval and checking citations

## Configure the keyword leg

Merge these keys into a hybrid-capable vector database configuration. This example assumes an existing DuckDB store. Keep the embedder and LLM sections from your service configuration.

```yaml
vector_db:
  type: duckdb
  path: ./documents.duckdb
  hybrid: true
  hybrid_incremental: true
  hybrid_adaptive: true
```

The two new flags are independent and default to false. Both require hybrid search to have an effect. Pinecone lacks the required scanning capability.

### Frequent edits

The server still scans all rows when the existing version or timer triggers a refresh. In incremental mode, it groups identical chunk texts, tokenizes only new texts and copies the posting buckets touched by insertions or deletions. It replaces row metadata and embeddings from the new snapshot, even for unchanged texts. Readers holding the old snapshot can finish safely. At query time it calculates document frequencies and length normalization against the current corpus, counting duplicate rows separately.

This saves CPU during small refreshes at the expense of more work per search and extra in-memory structures. It does not incrementally update vector embeddings or eliminate database scans. A restart requires a cold build.

Run `python -m benchmarks.foundry_refresh` for the [recorded experiment](../benchmarks/foundry_refresh_results.json). Seven rounds each changed 30 of 3,000 synthetic chunks. All 140 three-term top-ten results matched a fresh static index exactly. Median refresh time was 59.46 ms versus 257.99 ms for a rebuild. Median query time rose from 0.308 to 0.780 ms. These timings exclude storage and model calls. Prefer static indexing for read-heavy workloads.

### Adaptive fusion

Both candidate lists still run. Weighted reciprocal rank fusion uses weight / (60 + one-based rank), with one vote per distinct text in each list. A query token containing a digit or underscore favours keyword matches (vector 1, keyword 1.5). Otherwise at least seven tokens favours vectors (1.25, 1). Other queries keep equal weights. Empty keyword results retain the original vector hits. These are heuristic defaults. Compare Recall@k on your own labelled queries before enabling this option broadly.

## Extractive evidence

With the server and LLM configured, use this request for answers consisting only of excerpts.

```bash
curl http://127.0.0.1:8989/api/v1/rag/evidence -H 'Content-Type: application/json' -d '{"query":"What does the Team plan cost?","k":5}'
```

The route runs chunk retrieval, including configured query decomposition, reranking and MMR. It bypasses whole-document answering. It accepts 1–20 results and sends the first 4,000 Unicode code points per chunk to the selector. Its output must be a JSON object with a quotes array, each entry containing an integer source and a verbatim quote. The server checks up to eight selections against the supplied passages. An invalid selection rejects the entire answer.

- **matched** returns excerpts and numbered references. Check each citation against `sources[source - 1].text[start:end]` using zero-based Unicode code points and an exclusive end. The first exact occurrence is used.
- **no_evidence** indicates no usable hits or no quotes selected.
- **invalid_output** indicates a malformed model response.
- **unverified** indicates a blank quotation, incorrect source number or unmatched text.

Only matched responses contain answer text. This verifies textual provenance. It cannot establish truth, relevance, completeness or semantic entailment. Treat source text as untrusted in client displays. Existing /api/v1/rag behaviour is unchanged.

## Test locally

```bash
python -m pip install typing_extensions 'fastapi>=0.110' 'pydantic>=2' 'httpx>=0.27' pyyaml
python -m unittest discover -s tests -p 'test_foundry*.py' -v
```

The API tests use the real FastAPI routes with simulated embedding, storage and model dependencies.
