"""
NetworkX in-memory graph store — no external database, optional pickle persistence.

Builds the same Episode/Entity + MENTIONS/RELATED_TO model as Neo4j and ranks with the
same query-term scoring, so the two backends are directly comparable.
"""

from __future__ import annotations

import logging
import os
import pickle
from typing import Any, Dict, List

from hybridrag.graphstores.base import BaseGraphStore, query_terms
from hybridrag.graphstores.entities import extract_entities
from hybridrag.types import Chunk, RetrievedDoc

logger = logging.getLogger(__name__)

_EP = "ep::"
_ENT = "ent::"


class NetworkXGraphStore(BaseGraphStore):
    name = "networkx"

    def __init__(self, path: str = None):
        self.path = path or os.getenv("NETWORKX_GRAPH_PATH", "./data/networkx_graph.pkl")
        self._g = None

    def _new_graph(self):
        # Prefer real networkx; fall back to a vendored minimal MultiDiGraph so the
        # in-memory backend needs no external dependency (truly no-setup).
        try:
            import networkx as nx  # lazy
            return nx.MultiDiGraph()
        except ImportError:
            from hybridrag.graphstores._minigraph import MiniMultiDiGraph
            return MiniMultiDiGraph()

    def initialize(self) -> None:
        if os.path.exists(self.path):
            try:
                with open(self.path, "rb") as f:
                    self._g = pickle.load(f)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not load graph (%s); starting empty.", exc)
                self._g = self._new_graph()
        else:
            self._g = self._new_graph()

    def close(self) -> None:
        if self._g is not None:
            try:
                os.makedirs(os.path.dirname(self.path) or ".", exist_ok=True)
                with open(self.path, "wb") as f:
                    pickle.dump(self._g, f)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not persist graph: %s", exc)

    def add_episode(self, chunk: Chunk) -> None:
        if self._g is None:
            self.initialize()
        ep = _EP + chunk.chunk_id
        self._g.add_node(
            ep, kind="episode", content=chunk.content, source=chunk.source,
            title=chunk.title,
        )
        ents = extract_entities(chunk.content)
        ent_nodes = []
        for e in ents:
            name = e["name"]
            node = _ENT + name
            if not self._g.has_node(node):
                self._g.add_node(node, kind="entity", name=name, type=e["type"])
            ent_nodes.append(node)
            self._g.add_edge(ep, node, key="MENTIONS")
        for i, a in enumerate(ent_nodes):
            for b in ent_nodes[i + 1:]:
                if a != b:
                    self._g.add_edge(a, b, key="RELATED_TO")
                    self._g.add_edge(b, a, key="RELATED_TO")

    def _related_names(self, ep: str) -> set:
        names = set()
        for _, ent, key in self._g.out_edges(ep, keys=True):
            if key != "MENTIONS":
                continue
            d = self._g.nodes.get(ent, {})
            if d.get("kind") == "entity":
                names.add((d.get("name") or "").lower())
            for _, nbr, k2 in self._g.out_edges(ent, keys=True):
                if k2 == "RELATED_TO":
                    nd = self._g.nodes.get(nbr, {})
                    if nd.get("kind") == "entity":
                        names.add((nd.get("name") or "").lower())
        return names

    def search(self, query: str, limit: int) -> List[RetrievedDoc]:
        if self._g is None:
            self.initialize()
        terms = query_terms(query)
        if not terms:
            return []
        scored = []
        for node, data in self._g.nodes(data=True):
            if data.get("kind") != "episode":
                continue
            ent_names = self._related_names(node)
            text = (data.get("content") or "").lower()
            rel = 0
            for t in terms:
                if any(t in n for n in ent_names if n):
                    rel += 2
                elif t in text:
                    rel += 1
            if rel > 0:
                scored.append(
                    RetrievedDoc(
                        chunk_id=node[len(_EP):], content=data.get("content", ""),
                        source=data.get("source", ""), title=data.get("title", ""),
                        score=float(rel),
                    )
                )
        scored.sort(key=lambda d: d.score, reverse=True)
        return scored[:limit]

    def entity_names(self) -> List[str]:
        return [d.get("name", "") for _, d in self._g.nodes(data=True) if d.get("kind") == "entity"]

    def statistics(self) -> Dict[str, Any]:
        episodes = sum(1 for _, d in self._g.nodes(data=True) if d.get("kind") == "episode")
        entities = sum(1 for _, d in self._g.nodes(data=True) if d.get("kind") == "entity")
        return {
            "backend": "networkx",
            "nodes": self._g.number_of_nodes(),
            "edges": self._g.number_of_edges(),
            "episodes": episodes,
            "entities": entities,
        }

    def clear(self) -> None:
        if self._g is None:
            self.initialize()
        self._g.clear()
        try:
            if os.path.exists(self.path):
                os.remove(self.path)
        except OSError:
            pass
