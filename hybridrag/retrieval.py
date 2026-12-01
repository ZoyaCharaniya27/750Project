"""
Retrieval modes: vector, graph, hybrid (fused RRF), plus bm25 and closed_book baselines.

Also context assembly with a shared total-char budget so comparisons across modes are not
comparisons of context length (design plan, p.6/p.20).
"""

from __future__ import annotations

import time
from typing import Dict, List, Optional

from hybridrag.config import RRF_K
from hybridrag.types import RetrievalResult, RetrievedDoc

MAX_CHUNK_CHARS = 1200


def _rrf(lists: List[List[RetrievedDoc]], limit: int, k: int = RRF_K) -> List[RetrievedDoc]:
    """Reciprocal Rank Fusion over several ranked lists, de-duped by chunk_id/content."""
    scores: Dict[str, float] = {}
    best: Dict[str, RetrievedDoc] = {}

    def key(d: RetrievedDoc) -> str:
        return d.chunk_id or (d.content or "")[:120]

    for lst in lists:
        for rank, d in enumerate(lst, start=1):
            kk = key(d)
            scores[kk] = scores.get(kk, 0.0) + 1.0 / (k + rank)
            if kk not in best:
                best[kk] = d

    ordered = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    out = []
    for kk, sc in ordered[:limit]:
        d = best[kk]
        out.append(RetrievedDoc(
            chunk_id=d.chunk_id, content=d.content, source=d.source,
            title=d.title, score=sc, metadata=d.metadata,
        ))
    return out


def run_vector(vstore, embedding: List[float], limit: int) -> RetrievalResult:
    start = time.perf_counter()
    try:
        docs = vstore.vector_search(embedding, limit)
        return RetrievalResult("vector", docs, (time.perf_counter() - start) * 1000.0)
    except Exception as exc:  # noqa: BLE001
        return RetrievalResult("vector", [], (time.perf_counter() - start) * 1000.0, str(exc))


def run_graph(gstore, query: str, limit: int) -> RetrievalResult:
    start = time.perf_counter()
    try:
        docs = gstore.search(query, limit)
        return RetrievalResult("graph", docs, (time.perf_counter() - start) * 1000.0)
    except Exception as exc:  # noqa: BLE001
        return RetrievalResult("graph", [], (time.perf_counter() - start) * 1000.0, str(exc))


def run_hybrid(vstore, gstore, embedding: List[float], query: str, limit: int) -> RetrievalResult:
    """Fused: always run BOTH vector and graph, merge with RRF. Degrades if one errors."""
    start = time.perf_counter()
    pool = max(limit * 2, limit)
    vres = run_vector(vstore, embedding, pool)
    gres = run_graph(gstore, query, pool)
    merged = _rrf([vres.docs, gres.docs], limit)
    errs = "; ".join(e for e in (vres.error, gres.error) if e)
    return RetrievalResult("hybrid", merged, (time.perf_counter() - start) * 1000.0, errs)


def run_bm25(index, query: str, limit: int) -> RetrievalResult:
    """Pure lexical baseline (requires a prebuilt BM25 index)."""
    start = time.perf_counter()
    if index is None:
        return RetrievalResult("bm25", [], 0.0, "bm25_index_unavailable")
    try:
        docs = index.search(query, limit)
        return RetrievalResult("bm25", docs, (time.perf_counter() - start) * 1000.0)
    except Exception as exc:  # noqa: BLE001
        return RetrievalResult("bm25", [], (time.perf_counter() - start) * 1000.0, str(exc))


def run_closed_book() -> RetrievalResult:
    """No retrieval; the model answers from memory (contamination baseline V0)."""
    return RetrievalResult("closed_book", [], 0.0)


def build_context(result: RetrievalResult, max_chars: int) -> str:
    """Assemble numbered context, per-chunk + total-budget capped (shared across modes)."""
    parts: List[str] = []
    used = 0
    for i, d in enumerate(result.docs, start=1):
        content = (d.content or "").strip()
        if not content:
            continue
        if len(content) > MAX_CHUNK_CHARS:
            content = content[:MAX_CHUNK_CHARS] + " ..."
        header = f"[{i}] {d.title or d.source}".strip()
        block = f"{header}\n{content}"
        remaining = max_chars - used
        if remaining <= 0:
            break
        if len(block) > remaining:
            parts.append(block[:remaining].rstrip() + " ...")
            break
        parts.append(block)
        used += len(block) + 2
    return "\n\n".join(parts)
