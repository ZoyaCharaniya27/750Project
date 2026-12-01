"""Qdrant vector store (local path or server), cosine distance."""

from __future__ import annotations

import os
import uuid
from typing import List

from hybridrag.types import Chunk, RetrievedDoc
from hybridrag.vectorstores.base import BaseVectorStore

_COLLECTION = "hr_chunks"


class QdrantStore(BaseVectorStore):
    name = "qdrant"

    def __init__(self, dimension: int = 384, path: str = None, url: str = None):
        super().__init__(dimension)
        self.path = path or os.getenv("QDRANT_PATH", "./data/qdrant")
        self.url = url or os.getenv("QDRANT_URL")
        self._client = None

    def initialize(self) -> None:
        from qdrant_client import QdrantClient  # lazy
        from qdrant_client.models import Distance, VectorParams

        self._client = (
            QdrantClient(url=self.url) if self.url else QdrantClient(path=self.path)
        )
        existing = {c.name for c in self._client.get_collections().collections}
        if _COLLECTION not in existing:
            self._client.create_collection(
                collection_name=_COLLECTION,
                vectors_config=VectorParams(size=self.dimension, distance=Distance.COSINE),
            )

    def close(self) -> None:
        if self._client is not None:
            try:
                self._client.close()
            except Exception:
                pass
            self._client = None

    def add_chunks(self, chunks: List[Chunk]) -> int:
        from qdrant_client.models import PointStruct

        points, added = [], 0
        for c in chunks:
            if c.embedding is None:
                continue
            points.append(
                PointStruct(
                    id=str(uuid.uuid4()),
                    vector=c.embedding,
                    payload={
                        "chunk_id": c.chunk_id, "content": c.content,
                        "title": c.title, "source": c.source,
                    },
                )
            )
            added += 1
        if points:
            self._client.upsert(collection_name=_COLLECTION, points=points)
        return added

    def vector_search(self, embedding: List[float], limit: int) -> List[RetrievedDoc]:
        hits = self._client.search(
            collection_name=_COLLECTION, query_vector=embedding, limit=limit
        )
        out = []
        for h in hits:
            p = h.payload or {}
            out.append(
                RetrievedDoc(
                    chunk_id=p.get("chunk_id", ""), content=p.get("content", ""),
                    title=p.get("title", ""), source=p.get("source", ""),
                    score=float(h.score),
                )
            )
        return out

    def count(self) -> int:
        return int(self._client.count(collection_name=_COLLECTION).count)

    def clear(self) -> None:
        if self._client is not None:
            try:
                self._client.delete_collection(_COLLECTION)
            except Exception:
                pass
        self.initialize()
