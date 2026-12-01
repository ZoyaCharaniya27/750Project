"""
Neo4j graph store — same Episode/Entity model and query-term ranking as NetworkX.

Ranking is done in Cypher: score each episode by how many query terms match the entities
it MENTIONS (and their one-hop RELATED_TO neighbours) or its content.
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from hybridrag.graphstores.base import BaseGraphStore, query_terms
from hybridrag.graphstores.entities import extract_entities
from hybridrag.types import Chunk, RetrievedDoc


class Neo4jGraphStore(BaseGraphStore):
    name = "neo4j"

    def __init__(self, uri: str = None, user: str = None, password: str = None):
        self.uri = uri or os.getenv("NEO4J_URI", "bolt://localhost:7687")
        self.user = user or os.getenv("NEO4J_USER", "neo4j")
        self.password = password or os.getenv("NEO4J_PASSWORD")
        self._driver = None

    def initialize(self) -> None:
        from neo4j import GraphDatabase  # lazy

        if not self.password:
            raise ValueError("NEO4J_PASSWORD not set for neo4j backend.")
        self._driver = GraphDatabase.driver(self.uri, auth=(self.user, self.password))
        with self._driver.session() as s:
            s.run("CREATE INDEX hr_entity IF NOT EXISTS FOR (e:HREntity) ON (e.name)")
            s.run("CREATE INDEX hr_episode IF NOT EXISTS FOR (e:HREpisode) ON (e.id)")

    def close(self) -> None:
        if self._driver is not None:
            self._driver.close()
            self._driver = None

    def add_episode(self, chunk: Chunk) -> None:
        ents = extract_entities(chunk.content)
        with self._driver.session() as s:
            s.run(
                "MERGE (e:HREpisode {id:$id}) "
                "SET e.content=$content, e.source=$source, e.title=$title",
                id=chunk.chunk_id, content=chunk.content, source=chunk.source, title=chunk.title,
            )
            names = [e["name"] for e in ents if e.get("name")]
            for name in names:
                s.run("MERGE (n:HREntity {name:$name})", name=name)
                s.run(
                    "MATCH (ep:HREpisode {id:$id}),(n:HREntity {name:$name}) "
                    "MERGE (ep)-[:HR_MENTIONS]->(n)",
                    id=chunk.chunk_id, name=name,
                )
            for i, a in enumerate(names):
                for b in names[i + 1:]:
                    if a != b:
                        s.run(
                            "MATCH (x:HREntity {name:$a}),(y:HREntity {name:$b}) "
                            "MERGE (x)-[:HR_RELATED]-(y)",
                            a=a, b=b,
                        )

    def search(self, query: str, limit: int) -> List[RetrievedDoc]:
        terms = query_terms(query)
        if not terms:
            return []
        cypher = (
            "MATCH (e:HREpisode) "
            "OPTIONAL MATCH (e)-[:HR_MENTIONS]->(d:HREntity) "
            "OPTIONAL MATCH (d)-[:HR_RELATED]-(n:HREntity) "
            "WITH e, collect(DISTINCT d)+collect(DISTINCT n) AS ents "
            "WITH e, ents, reduce(s=0, t IN $terms | s + CASE "
            "  WHEN any(x IN ents WHERE x IS NOT NULL AND toLower(x.name) CONTAINS t) THEN 2 "
            "  WHEN toLower(e.content) CONTAINS t THEN 1 ELSE 0 END) AS rel "
            "WHERE rel > 0 "
            "RETURN e.id AS id, e.content AS content, e.source AS source, "
            "e.title AS title, rel AS score ORDER BY score DESC LIMIT $limit"
        )
        with self._driver.session() as s:
            rows = list(s.run(cypher, terms=terms, limit=limit))
        return [
            RetrievedDoc(
                chunk_id=r["id"], content=r["content"] or "", source=r["source"] or "",
                title=r["title"] or "", score=float(r["score"]),
            )
            for r in rows
        ]

    def entity_names(self) -> List[str]:
        with self._driver.session() as s:
            rows = list(s.run("MATCH (n:HREntity) RETURN n.name AS name"))
        return [r["name"] for r in rows if r["name"]]

    def statistics(self) -> Dict[str, Any]:
        with self._driver.session() as s:
            episodes = s.run("MATCH (e:HREpisode) RETURN count(e) AS c").single()["c"]
            entities = s.run("MATCH (n:HREntity) RETURN count(n) AS c").single()["c"]
            rels = s.run("MATCH ()-[r]->() RETURN count(r) AS c").single()["c"]
        return {
            "backend": "neo4j", "nodes": episodes + entities, "edges": rels,
            "episodes": episodes, "entities": entities,
        }

    def clear(self) -> None:
        with self._driver.session() as s:
            s.run("MATCH (e:HREpisode) DETACH DELETE e")
            s.run("MATCH (n:HREntity) DETACH DELETE n")
