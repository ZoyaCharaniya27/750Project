"""Abstract vector-store interface. All backends return the same RetrievedDoc contract."""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from typing import List

from hybridrag.types import Chunk, RetrievedDoc


class BaseVectorStore(ABC):
    name: str = "base"

    def __init__(self, dimension: int = 384):
        self.dimension = dimension

    @abstractmethod
    def initialize(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def add_chunks(self, chunks: List[Chunk]) -> int:
        """Persist chunk embeddings. Returns number written."""

    @abstractmethod
    def vector_search(self, embedding: List[float], limit: int) -> List[RetrievedDoc]:
        """Dense similarity search, best-first."""

    @abstractmethod
    def count(self) -> int: ...

    @abstractmethod
    def clear(self) -> None: ...


def cosine(a: List[float], b: List[float]) -> float:
    """Cosine similarity; 0.0 for empty/degenerate/mismatched vectors."""
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = na = nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / (math.sqrt(na) * math.sqrt(nb))
