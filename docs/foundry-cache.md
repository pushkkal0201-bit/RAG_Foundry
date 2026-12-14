# Reusing verified evidence selections

Enable this only on a trusted, single-tenant service with a fixed model and policy. Merge the following into the existing YAML. Omit `evidence_cache` or set it to null to disable reuse (the default). Restart the worker after changes.

```yaml
rag:
  evidence_cache:
    min_similarity: 0.985
    ttl_seconds: 120
    max_entries: 128
```

## Request flow

1. POST to `/api/v1/rag/evidence` as described in the [evidence guide](foundry-live.md). The server embeds and retrieves on every request. Cache reuse skips only the selection call. Decomposed queries bypass it. Other endpoints do not use it.
2. The key covers the requested k and the ordered, full text and metadata of every retrieved chunk. Similarity scores can vary without changing this scope. An edit, removal, addition or reorder affecting those sources prevents reuse. The server depends on the backend returning current data. It cannot detect changes invisible to retrieval.
3. Within a scope the server prefers an exact question hash, otherwise the closest cosine match at or above the threshold. Selected numeric tokens, identifiers, English polarity words and double-quoted phrases must agree. Missing or invalid vectors bypass reuse.
4. Only matched selections enter the cache. Every hit is rechecked verbatim against the current passages. Empty retrieval returns no evidence. A changed source set leaves the old entry unreachable for the new set. Old entries remain in memory until eviction, lazy expiry or worker restart. This is logical invalidation, not immediate erasure.

## Operations and limits

GET `/api/v1/stats` exposes per-worker `evidence_cache` counters for exact and semantic hits, misses, expirations, evictions and current entries. Bypasses and empty retrievals do not count as misses. Entries contain normalized vectors, hashes and selected quotes. Treat them as sensitive. Capacity is in entries, not bytes. The worker uses least-recently-used eviction and a fixed lifetime from insertion. Concurrent cold requests may each invoke the model.

The threshold is a starting heuristic. Similar questions can require different answers even when they share all sources. A verbatim quote can still be irrelevant. Measure false reuse on labelled paraphrases and near-miss questions with your own embedder before enabling this feature. Keep caching disabled for shared tenants, sensitive workloads or cases requiring immediate purge. A worker restart clears its cache.

## Reproduce the checks

```bash
python -m unittest discover -s tests -p 'test_foundry_cache.py' -v
```

The controlled API test uses simulated vectors, model and store. It asks a question, repeats it, paraphrases it, changes the price and deletes the passage. Five requests produce five retrievals, two selection calls, one exact hit, one semantic hit and one empty retrieval. The test verifies changed and missing answers. It measures control flow only. It does not establish latency savings or model accuracy.
