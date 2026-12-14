# Retrieval monitor

Merge the following option into your server configuration and restart the API worker.

```yaml
server:
  observability: true
```

Open [the dashboard](http://127.0.0.1:8989/observability) on the default API port. It works even with the embedded chat UI disabled. The HTML and [JSON snapshot](http://127.0.0.1:8989/api/v1/observability) are both disabled by default. Keep the service on loopback or behind authenticated access. The dashboard has no separate login.

The page polls every five seconds. Pause stops polling in this tab. Server counters continue to advance. If polling fails, the last display remains visible with a retry warning.

- Traffic counts completed POST requests to retrieve, rag and rag/evidence, including legacy aliases. The chart shows 30 ten-second buckets with the current bucket still in progress. Dashboard polling does not inflate the chart.
- Request and HTTP error totals accumulate since worker startup. The nearest-rank p50 and p95 use up to 512 recent calls per route, including errors. Durations cover ASGI handling through response completion, excluding browser-to-server network time.
- Citation percentages count completed evidence selections, including no-evidence outcomes. Matched means a quote was found in a retrieved passage. It does not establish answer quality.
- Cache hit rate divides exact plus semantic hits by hits plus misses. Disabled caches and empty denominators have distinct display states. See [cache behaviour](foundry-cache.md).

The monitor retains aggregate counts and short timing windows. It does not store request bodies, queries or source content. Data resets on restart. Multiple workers have independent metrics and polling can switch between workers. Use one worker for a consistent view.

The focused CI workflow runs browser checks using simulated dependencies and saves desktop and mobile screenshots as the dashboard-preview artifact.
