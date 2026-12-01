"""Swappable vector-store adapters (pgvector, Qdrant, Chroma) + an offline memory store."""

from hybridrag.vectorstores.base import BaseVectorStore
from hybridrag.vectorstores.factory import create_vector_store

__all__ = ["BaseVectorStore", "create_vector_store"]
