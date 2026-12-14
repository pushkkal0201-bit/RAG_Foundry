"""Worker-local cache of verified extractive selections, scoped to fresh retrieval."""

import hashlib
import json
import math
import re
import time
from collections import OrderedDict
from dataclasses import dataclass


def fingerprint(sources):
    """Use the full ordered source payload except query-dependent scores."""
    digest = hashlib.sha256()
    for source in sources:
        item = json.dumps([source.text, source.metadata], sort_keys=True, separators=(",", ":"),
                          allow_nan=False)
        digest.update(item.encode())
    return digest.digest()


def guard(query):
    # Cosine similarity alone often conflates numbers, negations and quoted names.
    words = re.findall(r"[+−-]?\w+(?:[./:-]\w+)*%?|[<>!=]=?", query)
    polarity = {"no", "not", "never", "without", "except", "exclude", "before", "after",
                "less", "more", "above", "below", "cannot", "t", "enabled", "disabled",
                "allow", "deny", "include", "excluding", "only", "unless"}
    protected = [w for w in words if w.casefold() in polarity or w.isupper()
                 or any(c.isdigit() or c in "_./:-<>!=" for c in w)]
    return tuple(protected), tuple(re.findall(r'"([^"]*)"', query))


@dataclass(frozen=True)
class Key:
    scope: bytes
    question: bytes
    vector: tuple[float, ...]


def make_key(query, embedding, sources, k):
    norm = math.hypot(*embedding)
    if not norm or not math.isfinite(norm):
        return None
    try:
        scope = hashlib.sha256(fingerprint(sources) + repr((k, guard(query))).encode()).digest()
    except (TypeError, ValueError, OverflowError):
        return None
    return Key(scope, hashlib.sha256(query.encode()).digest(), tuple(x / norm for x in embedding))


class EvidenceCache:
    """Synchronous operations run on the app event loop. Hits never extend expiry."""

    def __init__(self, config, clock=time.monotonic):
        self.config = config
        self.clock = clock
        self.entries = OrderedDict()
        self.counts = {"exact": 0, "semantic": 0, "misses": 0, "evictions": 0, "expired": 0}

    def _expire(self):
        now = self.clock()
        for key, (deadline, _) in list(self.entries.items()):
            if deadline <= now:
                del self.entries[key]
                self.counts["expired"] += 1

    def lookup(self, key):
        self._expire()
        match = None
        best = -1.0
        kind = "semantic"
        for candidate in reversed(self.entries):
            if candidate.scope != key.scope or len(candidate.vector) != len(key.vector):
                continue
            if candidate.question == key.question:
                match, kind = candidate, "exact"
                break
            score = sum(a * b for a, b in zip(candidate.vector, key.vector))
            if score >= self.config.min_similarity and score > best:
                best, match = score, candidate
        if match is None:
            self.counts["misses"] += 1
            return None
        self.entries.move_to_end(match)
        self.counts[kind] += 1
        return self.entries[match][1]

    def store(self, key, selection):
        self._expire()
        self.entries[key] = (self.clock() + self.config.ttl_seconds, selection)
        self.entries.move_to_end(key)
        if len(self.entries) > self.config.max_entries:
            self.entries.popitem(last=False)
            self.counts["evictions"] += 1

    def stats(self):
        self._expire()
        return {**self.counts, "entries": len(self.entries)}
