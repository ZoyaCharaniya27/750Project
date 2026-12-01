"""
Shared data types — the contract every module depends on.

Kept dependency-free (stdlib only) so any module can import it without pulling in DB or
model libraries.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional

# The retrieval modes under comparison, plus the two baselines.
RETRIEVAL_MODES = ("vector", "graph", "hybrid")
BASELINE_MODES = ("closed_book", "bm25")
ALL_MODES = RETRIEVAL_MODES + BASELINE_MODES

# Query types for the accuracy breakdown (the plan's central figure).
QUERY_TYPES = ("single_hop", "multi_hop", "comparison", "temporal", "global")

VECTOR_BACKENDS = ("pgvector", "qdrant", "chroma")
GRAPH_BACKENDS = ("neo4j", "networkx")
ROUTER_LEVELS = ("none", "rules", "llm", "oracle")


@dataclass
class Chunk:
    """One unit of retrievable text. The SAME chunks feed vector and graph indexing."""

    chunk_id: str
    doc_id: str
    content: str
    title: str = ""
    source: str = ""          # relative corpus path, used for recall@k grounding
    index: int = 0            # position within the document
    embedding: Optional[list] = None
    token_count: Optional[int] = None
    metadata: dict = field(default_factory=dict)


@dataclass
class Question:
    """One evaluation question with gold grounding for recall@k."""

    id: str
    question: str
    answer: str = ""
    # All gold supporting passages (multi-hop); the first is kept for single-label recall.
    gold_sources: list = field(default_factory=list)
    query_type: str = "single_hop"
    split: str = "test"       # "dev" | "test"
    answerable: bool = True    # False for MuSiQue/MultiHop-RAG style unanswerable items
    must_include: list = field(default_factory=list)
    metadata: dict = field(default_factory=dict)

    @property
    def gold_source(self) -> Optional[str]:
        return self.gold_sources[0] if self.gold_sources else None


@dataclass
class RetrievedDoc:
    """One retrieved chunk with a score. The common currency between retrievers."""

    chunk_id: str
    content: str
    source: str = ""
    score: float = 0.0
    title: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class RetrievalResult:
    """Output of one retrieval call."""

    mode: str
    docs: list = field(default_factory=list)   # list[RetrievedDoc], best-first
    latency_ms: float = 0.0
    error: str = ""

    @property
    def num_docs(self) -> int:
        return len(self.docs)


@dataclass
class Generation:
    """Output of one LLM generation call."""

    answer: str = ""
    latency_ms: float = 0.0
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    total_tokens: Optional[int] = None
    error: str = ""


@dataclass
class Scores:
    """Answer-quality scores for one (question, generation)."""

    exact_match: Optional[float] = None
    token_f1: Optional[float] = None
    keyword_coverage: Optional[float] = None
    recall_at_k: Optional[float] = None       # 1/0: any gold retrieved
    multi_hop_recall: Optional[float] = None  # fraction of gold passages retrieved
    relevant_rank: Optional[int] = None
    judge: Optional[float] = None             # optional LLM-judge correctness 0..1
