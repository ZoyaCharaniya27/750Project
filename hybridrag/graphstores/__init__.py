"""Swappable graph-store adapters (Neo4j, NetworkX)."""

from hybridrag.graphstores.base import BaseGraphStore
from hybridrag.graphstores.factory import create_graph_store

__all__ = ["BaseGraphStore", "create_graph_store"]
