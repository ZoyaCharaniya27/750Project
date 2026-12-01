"""Configuration resolved from CLI args and environment, with validation."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import List, Optional

from hybridrag.types import (
    ALL_MODES,
    GRAPH_BACKENDS,
    ROUTER_LEVELS,
    VECTOR_BACKENDS,
)

# Embedding dimension of the reference embedder (all-MiniLM-L6-v2).
DEFAULT_DIMENSION = 384
# Shared total context budget (chars) applied to every mode, so comparisons are not
# comparisons of context length (design plan, p.6/p.20).
DEFAULT_CONTEXT_CHARS = 6000
# RRF constant for fused hybrid retrieval (design plan, p.4 step 5).
RRF_K = 60


def _as_bool(value: Optional[str], default: bool = False) -> bool:
    if value is None:
        return default
    return value.strip().lower() in ("1", "true", "yes", "on")


@dataclass
class BenchConfig:
    dataset: str
    questions_path: str
    vector_backends: List[str]
    graph_backends: List[str]
    llms: List[str]
    modes: List[str]
    router: str = "none"
    router_model: Optional[str] = None
    output_path: str = "results/results.csv"
    limit: int = 5
    dimension: int = DEFAULT_DIMENSION
    context_chars: int = DEFAULT_CONTEXT_CHARS
    text_weight: float = 0.3
    max_questions: Optional[int] = None
    judge_model: Optional[str] = None
    use_embedding_score: bool = True

    def validate(self) -> None:
        for m in self.modes:
            if m not in ALL_MODES:
                raise ValueError(f"Unknown mode '{m}'. Valid: {', '.join(ALL_MODES)}")
        # 'memory' is the offline exact-search reference store (used by smoke/tests);
        # the three scored backends are VECTOR_BACKENDS.
        allowed_vector = set(VECTOR_BACKENDS) | {"memory"}
        for v in self.vector_backends:
            if v not in allowed_vector:
                raise ValueError(
                    f"Unknown vector backend '{v}'. Valid: {', '.join(sorted(allowed_vector))}"
                )
        for g in self.graph_backends:
            if g not in GRAPH_BACKENDS:
                raise ValueError(
                    f"Unknown graph backend '{g}'. Valid: {', '.join(GRAPH_BACKENDS)}"
                )
        if self.router not in ROUTER_LEVELS:
            raise ValueError(
                f"Unknown router '{self.router}'. Valid: {', '.join(ROUTER_LEVELS)}"
            )
        if self.judge_model and self.judge_model in self.llms:
            # Not fatal, but the plan requires an independent judge (protocol rule 3).
            import logging

            logging.getLogger(__name__).warning(
                "Judge model '%s' is also a generator under test; use an independent "
                "judge for an unbiased score.", self.judge_model,
            )


def _split(value: Optional[str]) -> List[str]:
    if not value:
        return []
    return [v.strip() for v in value.split(",") if v.strip()]


def resolve_config(args) -> BenchConfig:
    """Merge CLI args + env defaults into a validated BenchConfig."""
    vector_backends = list(getattr(args, "vector", None) or _split(os.getenv("VECTOR_BACKENDS")) or ["pgvector"])
    graph_backends = list(getattr(args, "graph", None) or _split(os.getenv("GRAPH_BACKENDS")) or ["networkx"])
    llms = list(getattr(args, "llms", None) or _split(os.getenv("HYBRIDRAG_LLMS")) or ["mistral"])
    router = getattr(args, "router", None) or "none"

    # When a router is active it picks ONE routable mode per question, but we still run all
    # routable modes so the report can compute a real oracle (and non-trivial regret).
    modes = list(getattr(args, "modes", None) or ["vector", "graph", "hybrid"])

    cfg = BenchConfig(
        dataset=getattr(args, "dataset", "hotpotqa"),
        questions_path=getattr(args, "questions", None)
        or os.path.join("data", f"{getattr(args, 'dataset', 'hotpotqa')}_questions.json"),
        vector_backends=[v.strip().lower() for v in vector_backends],
        graph_backends=[g.strip().lower() for g in graph_backends],
        llms=llms,
        modes=[m.strip().lower() for m in modes],
        router=router,
        router_model=getattr(args, "router_model", None),
        output_path=getattr(args, "out", None) or "results/results.csv",
        limit=getattr(args, "limit", None) or int(os.getenv("HYBRIDRAG_LIMIT", "5")),
        dimension=int(os.getenv("EMBEDDING_DIMENSION", str(DEFAULT_DIMENSION))),
        context_chars=int(os.getenv("CONTEXT_CHARS", str(DEFAULT_CONTEXT_CHARS))),
        text_weight=getattr(args, "text_weight", None) or 0.3,
        max_questions=getattr(args, "max_questions", None),
        judge_model=getattr(args, "judge", None),
        use_embedding_score=not getattr(args, "no_embedding_score", False),
    )
    cfg.validate()
    return cfg
