"""ChromaDB vector store (persistent local), cosine space."""

from __future__ import annotations

import os
from typing import List

from hybridrag.types import Chunk, RetrievedDoc
from hybridrag.vectorstores.base import BaseVectorStore

_COLLECTION = "hr_chunks"


class ChromaStore(BaseVectorStore):
    name = "chroma"

    def __init__(self, dimension: int = 384, path: str = None):
        super().__init__(dimension)
        self.path = path or os.getenv("CHROMA_PATH", "./data/chroma")
        self._client = None
        self._coll = None

    def initialize(self) -> None:
        import chromadb  # lazy

        self._client = chromadb.PersistentClient(path=self.path)
        self._coll = self._client.get_or_create_collection(
            name=_COLLECTION, metadata={"hnsw:space": "cosine"}
        )

    def close(self) -> None:
        self._client = None
        self._coll = None

    def add_chunks(self, chunks: List[Chunk]) -> int:
        ids, embs, docs, metas = [], [], [], []
        for c in chunks:
            if c.embedding is None:
                continue
            ids.append(c.chunk_id)
            embs.append(c.embedding)
            docs.append(c.content)
            metas.append({"title": c.title, "source": c.source, "chunk_id": c.chunk_id})
        if ids:
            self._coll.add(ids=ids, embeddings=embs, documents=docs, metadatas=metas)
        return len(ids)

    def vector_search(self, embedding: List[float], limit: int) -> List[RetrievedDoc]:
        res = self._coll.query(query_embeddings=[embedding], n_results=limit)
        out = []
        docs = (res.get("documents") or [[]])[0]
        metas = (res.get("metadatas") or [[]])[0]
        dists = (res.get("distances") or [[]])[0]
        for doc, meta, dist in zip(docs, metas, dists):
            meta = meta or {}
            # Chroma returns cosine distance; similarity = 1 - distance.
            out.append(
                RetrievedDoc(
                    chunk_id=meta.get("chunk_id", ""), content=doc or "",
                    title=meta.get("title", ""), source=meta.get("source", ""),
                    score=1.0 - float(dist),
                )
            )
        return out

    def count(self) -> int:
        return int(self._coll.count())

    def clear(self) -> None:
        if self._client is not None:
            try:
                self._client.delete_collection(_COLLECTION)
            except Exception:
                pass
        self.initialize()
