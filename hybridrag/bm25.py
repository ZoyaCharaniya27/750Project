"""Self-contained Okapi BM25 over the shared chunk set (lexical baseline V1)."""

from __future__ import annotations

import math
from collections import Counter
from typing import List

from hybridrag.text import tokenize
from hybridrag.types import Chunk, RetrievedDoc


class BM25Index:
    def __init__(self, chunks: List[Chunk], k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.chunks = list(chunks)
        self.toks = [tokenize(c.content) for c in self.chunks]
        self.dl = [len(t) for t in self.toks]
        self.N = len(self.chunks)
        self.avgdl = (sum(self.dl) / self.N) if self.N else 0.0
        self.tf = [Counter(t) for t in self.toks]
        df: Counter = Counter()
        for counts in self.tf:
            for term in counts:
                df[term] += 1
        self.idf = {
            t: max(0.0, math.log((self.N - d + 0.5) / (d + 0.5) + 1.0))
            for t, d in df.items()
        }

    def search(self, query: str, limit: int) -> List[RetrievedDoc]:
        if self.N == 0:
            return []
        q = [t for t in tokenize(query) if t in self.idf]
        if not q:
            return []
        scores = [0.0] * self.N
        for term in q:
            idf = self.idf[term]
            for i in range(self.N):
                f = self.tf[i].get(term, 0)
                if not f:
                    continue
                denom = f + self.k1 * (1 - self.b + self.b * (self.dl[i] / (self.avgdl or 1.0)))
                scores[i] += idf * (f * (self.k1 + 1)) / denom
        ranked = sorted(range(self.N), key=lambda i: scores[i], reverse=True)
        out = []
        for i in ranked[:limit]:
            if scores[i] <= 0.0:
                break
            c = self.chunks[i]
            out.append(RetrievedDoc(
                chunk_id=c.chunk_id, content=c.content, source=c.source,
                title=c.title, score=scores[i],
            ))
        return out
