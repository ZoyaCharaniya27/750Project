"""Factory: build a vector store by name, lazily importing its driver."""

from __future__ import annotations

from typing import Any, Optional

from hybridrag.config import DEFAULT_DIMENSION
from hybridrag.vectorstores.base import BaseVectorStore

VALID = ("pgvector", "qdrant", "chroma", "memory")


def create_vector_store(name: Optional[str] = None, dimension: int = DEFAULT_DIMENSION, **kw: Any) -> BaseVectorStore:
    name = (name or "memory").strip().lower()
    if name == "memory":
        from hybridrag.vectorstores.memory_store import MemoryVectorStore
        return MemoryVectorStore(dimension=dimension)
    if name == "pgvector":
        from hybridrag.vectorstores.pgvector_store import PgVectorStore
        return PgVectorStore(dimension=dimension, **kw)
    if name == "qdrant":
        from hybridrag.vectorstores.qdrant_store import QdrantStore
        return QdrantStore(dimension=dimension, **kw)
    if name == "chroma":
        from hybridrag.vectorstores.chroma_store import ChromaStore
        return ChromaStore(dimension=dimension, **kw)
    raise ValueError(f"Unknown vector backend '{name}'. Valid: {', '.join(VALID)}")
