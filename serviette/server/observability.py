"""Bounded, process-local request statistics without query or document contents."""

import math
import time
from collections import Counter, deque
from threading import Lock

ROUTES = {
    "/retrieve": "retrieve", "/api/v1/retrieve": "retrieve",
    "/rag": "rag", "/api/v1/rag": "rag", "/api/v1/rag/evidence": "evidence",
}


class Monitor:
    def __init__(self, clock=time.monotonic):
        self.clock = clock
        self.lock = Lock()
        self.started = clock()
        self.outcomes = Counter()
        self.codes = {route: Counter() for route in sorted(set(ROUTES.values()))}
        self.samples = {route: deque(maxlen=512) for route in self.codes}
        self.traffic = Counter()

    def record(self, route, code, elapsed):
        with self.lock:
            self.codes[route][code // 100] += 1
            self.samples[route].append(elapsed * 1000)
            tick = int(self.clock() // 10)
            self.traffic[tick] += 1
            for old in list(self.traffic):
                if old <= tick - 30:
                    del self.traffic[old]

    def outcome(self, status):
        with self.lock:
            self.outcomes[status] += 1

    def snapshot(self):
        with self.lock:
            now = self.clock()
            tick = int(now // 10)
            routes = {}
            for name, codes in self.codes.items():
                values = sorted(self.samples[name])
                routes[name] = {
                    "requests": sum(codes.values()), "client_errors": codes[4],
                    "server_errors": codes[5], "samples": len(values),
                    **{f"p{p}_ms": round(values[math.ceil(len(values)*p/100)-1], 2)
                       if values else None for p in (50, 95)},
                }
            return {
                "uptime_seconds": int(now - self.started), "routes": routes,
                "evidence": dict(self.outcomes),
                "requests_per_10s": [self.traffic[t] for t in range(tick - 29, tick + 1)],
            }


class ObserveRequests:
    def __init__(self, app, monitor):
        self.app = app
        self.monitor = monitor

    async def __call__(self, scope, receive, send):
        route = ROUTES.get(scope.get("path", ""))
        if not route or scope.get("method") != "POST":
            return await self.app(scope, receive, send)
        start = self.monitor.clock()
        status = 500

        async def tracked_send(message):
            nonlocal status
            if message["type"] == "http.response.start":
                status = message["status"]
            await send(message)

        try:
            await self.app(scope, receive, tracked_send)
        finally:
            self.monitor.record(route, status, self.monitor.clock() - start)
