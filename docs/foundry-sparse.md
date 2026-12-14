# RAG_Foundry · Inverted BM25 retrieval

This extension builds on Pathway Serviette as imported into pushkkal0201-bit/RAG_Foundry at d74d892d7e8a5a672fefe3d916355f04e0742de8. The original MIT licence and copyright remain in LICENSE. The benchmark reference is an unchanged snapshot of serviette/server/bm25.py at that revision. This change was developed with AI assistance.

## What changed

The previous implementation stored word counts by chunk and scanned the corpus for every matching query. The new index stores each term's list of matching rows and their precomputed BM25 contributions. For a query like “queue timeout” the scorer visits just those two lists. Rows containing both terms receive both contributions. Repeated query words continue to contribute repeatedly. A bounded heap selects the top k, resolving equal scores by original row order.

For P postings visited and M distinct matched rows, typical query work is O(P + M log(k+1)) plus tokenization. Working memory scales with M. Nonpositive k returns an empty list. The public constructor, payloads and search signature are unchanged. KeywordHybridMixin continues to own refresh, embedding selection and reciprocal rank fusion. The optimization applies when hybrid search is enabled and the in-process keyword leg runs.

## Reproduce from the project root

Use Python 3.12 and install typing_extensions for the existing accessor interface.

    python -m unittest discover -s tests -p test_foundry_sparse.py -v
    python -m benchmarks.foundry_sparse

The benchmark uses a fixed seed, 32 tokens per synthetic chunk, one identifier, one universal term and 30 random words from a vocabulary of 1,000. It alternates execution order, discards the first query in each category and reports the median of 30 top-10 searches. It checks every returned dictionary and score against the original. Build timing is one sample per implementation. Peak allocation is measured on a separate build with tracemalloc, excluding the existing corpus. See benchmarks/foundry_results.json for this run.

| 10,000 chunks | Scan median | Inverted median | Speedup |
|---|---:|---:|---:|
| Unique identifier | 8.025 ms | 0.013 ms | 600.47× |
| Three random terms | 13.131 ms | 0.973 ms | 13.49× |
| Universal term | 23.002 ms | 2.931 ms | 7.85× |

Build time rose from 314 to 862 ms and peak Python allocations from 23.73 to 29.65 MiB. In this run it took about 46 mixed queries to offset the extra build time. Frequent refreshes may outweigh savings. Validate on real documents and measure refresh frequency before deployment. The benchmark measures only BM25. It cannot establish answer quality, vector database performance or end-to-end latency.

The focused workflow is separate from the full project CI. The hybrid test uses a memory backend. Real database, model and concurrent-load checks remain outstanding.
