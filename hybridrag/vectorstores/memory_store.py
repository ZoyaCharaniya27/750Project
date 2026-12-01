"""
In-memory vector store — exact cosine search over stored chunk embeddings.

Needs no server, so it powers the offline smoke test and unit tests, and serves as the
exact-recall reference (like FAISS flat in the design plan). Not one of the three scored
backends, but a correctness baseline.
"""

from __future__ import annotations

from typing import List

from hybridrag.types import Chunk, RetrievedDoc
from hybridrag.vectorstores.base import BaseVectorStore, cosine


class MemoryVectorStore(BaseVectorStore):
    name = "memory"

    def __init__(self, dimension: int = 384):
        super().__init__(dimension)
        self._chunks: List[Chunk] = []

    def initialize(self) -> None:
        self._chunks = []

    def close(self) -> None:
        pass

    def add_chunks(self, chunks: List[Chunk]) -> int:
        added = 0
        for c in chunks:
            if c.embedding is None:
                continue
            self._chunks.append(c)
            added += 1
        return added

    def vector_search(self, embedding: List[float], limit: int) -> List[RetrievedDoc]:
        scored = []
        for c in self._chunks:
            s = cosine(embedding, c.embedding or [])
            scored.append((s, c))
        scored.sort(key=lambda t: t[0], reverse=True)
        return [
            RetrievedDoc(
                chunk_id=c.chunk_id,
                content=c.content,
                source=c.source,
                score=s,
                title=c.title,
                metadata=c.metadata,
            )
            for s, c in scored[:limit]
        ]

    def count(self) -> int:
        return len(self._chunks)

    def clear(self) -> None:
        self._chunks = []
