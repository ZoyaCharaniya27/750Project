"""pgvector (PostgreSQL) vector store. Uses an HNSW index with recorded params."""

from __future__ import annotations

import json
import os
from typing import List

from hybridrag.types import Chunk, RetrievedDoc
from hybridrag.vectorstores.base import BaseVectorStore

# HNSW params recorded and fixed across systems (design plan, p.4 step 4).
HNSW_M = 16
HNSW_EF_CONSTRUCTION = 64

_SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS hr_chunks (
    chunk_id   TEXT PRIMARY KEY,
    doc_id     TEXT,
    content    TEXT NOT NULL,
    title      TEXT,
    source     TEXT,
    embedding  vector(%(dim)s)
);
CREATE INDEX IF NOT EXISTS hr_chunks_embedding
    ON hr_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = %(m)s, ef_construction = %(efc)s);
"""


class PgVectorStore(BaseVectorStore):
    name = "pgvector"

    def __init__(self, dimension: int = 384, dsn: str = None):
        super().__init__(dimension)
        self.dsn = dsn or os.getenv("DATABASE_URL")
        self._conn = None

    def initialize(self) -> None:
        import psycopg  # lazy (psycopg3)

        if not self.dsn:
            raise ValueError("DATABASE_URL not set for pgvector backend.")
        self._conn = psycopg.connect(self.dsn, autocommit=True)
        with self._conn.cursor() as cur:
            cur.execute(_SCHEMA % {"dim": self.dimension, "m": HNSW_M, "efc": HNSW_EF_CONSTRUCTION})

    def close(self) -> None:
        if self._conn is not None:
            self._conn.close()
            self._conn = None

    def add_chunks(self, chunks: List[Chunk]) -> int:
        added = 0
        with self._conn.cursor() as cur:
            for c in chunks:
                if c.embedding is None:
                    continue
                cur.execute(
                    "INSERT INTO hr_chunks (chunk_id, doc_id, content, title, source, embedding) "
                    "VALUES (%s, %s, %s, %s, %s, %s) ON CONFLICT (chunk_id) DO NOTHING",
                    (c.chunk_id, c.doc_id, c.content, c.title, c.source,
                     "[" + ",".join(str(x) for x in c.embedding) + "]"),
                )
                added += 1
        return added

    def vector_search(self, embedding: List[float], limit: int) -> List[RetrievedDoc]:
        emb = "[" + ",".join(str(x) for x in embedding) + "]"
        with self._conn.cursor() as cur:
            cur.execute(
                "SELECT chunk_id, content, title, source, "
                "1 - (embedding <=> %s) AS sim "
                "FROM hr_chunks ORDER BY embedding <=> %s LIMIT %s",
                (emb, emb, limit),
            )
            rows = cur.fetchall()
        return [
            RetrievedDoc(chunk_id=r[0], content=r[1], title=r[2] or "", source=r[3] or "", score=float(r[4]))
            for r in rows
        ]

    def count(self) -> int:
        with self._conn.cursor() as cur:
            cur.execute("SELECT COUNT(*) FROM hr_chunks")
            return int(cur.fetchone()[0])

    def clear(self) -> None:
        with self._conn.cursor() as cur:
            cur.execute("DROP TABLE IF EXISTS hr_chunks")
        self.initialize()
