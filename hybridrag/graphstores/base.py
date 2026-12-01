"""
Abstract graph-store interface.

The graph is an Episode/Entity model built from the SAME chunks as the vector store:
  * Episode nodes = chunks (content, source, embedding).
  * Entity nodes  = extracted names.
  * MENTIONS      : Episode -> Entity.
  * RELATED_TO    : Entity -- Entity (co-occurrence within one episode).

search() ranks episodes by query-term match against mentioned entities (and their one-hop
neighbours) plus episode text — identical scoring across backends, so backends compare
fairly.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, List

from hybridrag.text import content_terms
from hybridrag.types import Chunk, RetrievedDoc


class BaseGraphStore(ABC):
    name: str = "base"

    @abstractmethod
    def initialize(self) -> None: ...

    @abstractmethod
    def close(self) -> None: ...

    @abstractmethod
    def add_episode(self, chunk: Chunk) -> None:
        """Add one chunk as an episode: extract entities, build MENTIONS/RELATED_TO."""

    @abstractmethod
    def search(self, query: str, limit: int) -> List[RetrievedDoc]:
        """Query-ranked episode retrieval, best-first."""

    @abstractmethod
    def statistics(self) -> Dict[str, Any]: ...

    @abstractmethod
    def clear(self) -> None: ...


def query_terms(query: str) -> List[str]:
    """Shared query tokenizer so every backend ranks identically."""
    terms = content_terms(query)
    if terms:
        return terms
    q = (query or "").lower().strip()
    return [q] if q else []
