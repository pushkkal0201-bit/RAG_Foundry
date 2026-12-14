# Measuring passage retrieval

Run from the repository root with Python 3.10+ and typing_extensions installed.

```bash
python -m benchmarks.foundry_eval -k 3
python -m benchmarks.foundry_eval -k 5 > report.json
```

The JSON report includes ranked passage IDs, applied weights, metrics for every query, macro averages and paired nDCG wins, losses and ties. The [recorded summaries](../benchmarks/foundry_eval_results.json) cover k of 1, 3, 5 and 10. The focused CI suite recomputes these summaries. Investigate any change before updating the reference.

## Demo results

The [24 questions and grades](../benchmarks/foundry_queries.json) were written with AI assistance against 18 blank-line passages from five fictional demo files. Four questions have two relevant passages. The offline vector leg uses cosine similarity over case-folded character trigram TF-IDF. It exercises fusion without a model download. It shares lexical cues with BM25 and cannot establish performance with neural embeddings.

| Method | Recall@3 | MRR@3 | nDCG@3 |
|---|---:|---:|---:|
| BM25 | 0.958333 | 0.979167 | 0.959761 |
| Trigram TF-IDF | 0.895833 | 0.958333 | 0.927734 |
| Equal weights | 0.937500 | 0.972222 | 0.948567 |
| Adaptive weights | 0.937500 | 0.972222 | 0.948567 |

At k=3, adaptive weighting changed three lists without changing any graded outcome. At k=5, it promoted a supporting passage about monthly billing from fifth to fourth on the cancellation question. That raised mean nDCG from 0.958744 to 0.959247. The other 23 questions tied. At k=1 and k=10 all paired nDCG values tied. Keep adaptive weighting optional until a larger, independently labelled corpus shows a reliable improvement.

## Use your own corpus

```bash
python -m benchmarks.foundry_eval --corpus ./documents --labels labels.json --rankings vectors.json -k 5
```

The inspector splits UTF-8 Markdown and plain text on blank lines. Identify each passage with its relative POSIX path and one-based first line. Label each query with grades from 1 (supporting) to 3 (highest). The demo uses 2 for a direct answer. Unlisted passages are treated as irrelevant. Recheck labels when files change.

Example labels for the bundled corpus

```json
{"129 EUR": {"pricing.md:5": 2}}
```

Optional vector rankings must contain exactly the same queries and unique known passage IDs in descending similarity order. Export from a vector-only run with the same passage boundaries. Supply at least k candidates when available. An empty list records a miss. Example for the single question above

```json
{"129 EUR": ["pricing.md:5", "faq.md:3"]}
```

Both legs supply up to k candidates to the server's reciprocal rank fusion function. The adaptive run uses the same query heuristic as the hybrid accessor. Identical text is collapsed by fusion, so distinct sources sharing text can affect passage-ID scores. This experiment excludes reranking, generation and model latency.

Recall divides the number of relevant retrieved passages by all labelled positives. Reciprocal rank is zero on a miss and otherwise the inverse first relevant rank. nDCG divides discounted gain by the ideal gain at the same cutoff, using (2^grade − 1) / log2(rank + 1). All three metrics are averaged equally across queries.
