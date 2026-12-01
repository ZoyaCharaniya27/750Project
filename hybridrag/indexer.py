"""
Build the ONE shared chunk set from a corpus, then load it into a vector store and/or a
graph store. The same Chunk objects feed both, so retrieval mode is the only variable.
"""

from __future__ import annotations

import json
from typing import List

from hybridrag import embeddings
from hybridrag.datasets.chunker import chunk_text
from hybridrag.types import Chunk


def build_chunks(corpus_path: str) -> List[Chunk]:
    """Read a *_corpus.jsonl and produce embedded chunks (shared by both stores)."""
    chunks: List[Chunk] = []
    with open(corpus_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            doc_id = obj.get("doc_id") or obj.get("source") or ""
            title = obj.get("title", "")
            source = obj.get("source", doc_id)
            pieces = chunk_text(obj.get("text", ""))
            for i, piece in enumerate(pieces):
                cid = f"{doc_id}#{i}"
                chunks.append(Chunk(
                    chunk_id=cid, doc_id=doc_id, content=piece, title=title,
                    source=source, index=i, embedding=embeddings.embed(piece),
                ))
    return chunks


def index_vector(vstore, chunks: List[Chunk]) -> int:
    vstore.initialize()
    vstore.clear()
    return vstore.add_chunks(chunks)


def index_graph(gstore, chunks: List[Chunk]) -> int:
    gstore.initialize()
    gstore.clear()
    for c in chunks:
        gstore.add_episode(c)
    return len(chunks)
