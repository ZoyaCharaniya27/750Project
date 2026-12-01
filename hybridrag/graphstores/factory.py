"""Factory: build a graph store by name, lazily importing its driver."""

from __future__ import annotations

from typing import Any, Optional

from hybridrag.graphstores.base import BaseGraphStore

VALID = ("neo4j", "networkx")


def create_graph_store(name: Optional[str] = None, **kw: Any) -> BaseGraphStore:
    name = (name or "networkx").strip().lower()
    if name == "networkx":
        from hybridrag.graphstores.networkx_store import NetworkXGraphStore
        return NetworkXGraphStore(**kw)
    if name == "neo4j":
        from hybridrag.graphstores.neo4j_store import Neo4jGraphStore
        return Neo4jGraphStore(**kw)
    raise ValueError(f"Unknown graph backend '{name}'. Valid: {', '.join(VALID)}")
