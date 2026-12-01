"""
Query router: picks a routable mode (vector/graph/hybrid) per question.

Levels (design plan R0/R1/R3 + oracle; R2 classifier and R4 fallback are out of scope):
  * none   — no routing (runner uses the configured modes).
  * rules  — R1 keyword/pattern rules.
  * llm    — R3 one LLM classification call, mapped to a mode.
  * oracle — post-hoc upper bound, computed in the report from measured scores.
"""

from __future__ import annotations

import logging
from typing import Optional

from hybridrag.query_types import classify

logger = logging.getLogger(__name__)

# Query type -> routable mode.
_TYPE_TO_MODE = {
    "single_hop": "vector",
    "multi_hop": "graph",
    "comparison": "graph",
    "temporal": "graph",
    "global": "hybrid",
}


def route_rules(question: str) -> str:
    """R1: classify by rules, map to a mode. Unknown -> hybrid (safe 'run both')."""
    qtype = classify(question)
    return _TYPE_TO_MODE.get(qtype, "hybrid")


_LLM_PROMPT = """Classify the question into exactly one category:
- FACT: single-hop factual lookup from one passage.
- MULTIHOP: needs chaining facts across passages.
- COMPARISON: compares two or more entities.
- GLOBAL: broad/thematic ("overall", "main themes").

Question: {q}

Reply with ONLY one word: FACT, MULTIHOP, COMPARISON, or GLOBAL.
Category:"""

_LLM_MAP = {"FACT": "vector", "MULTIHOP": "graph", "COMPARISON": "graph", "GLOBAL": "hybrid"}


def route_llm(question: str, model: str, generate_fn) -> str:
    """R3: one classification call via ``generate_fn(prompt, model) -> text``."""
    try:
        raw = (generate_fn(_LLM_PROMPT.format(q=question), model) or "").upper()
        for cat, mode in _LLM_MAP.items():
            if cat in raw:
                return mode
        return route_rules(question)
    except Exception as exc:  # noqa: BLE001
        logger.warning("LLM router failed (%s); using rules.", exc)
        return route_rules(question)


def choose_mode(router: str, question: str, model: Optional[str], generate_fn=None) -> str:
    if router == "rules":
        return route_rules(question)
    if router == "llm":
        return route_llm(question, model or "mistral", generate_fn)
    return "hybrid"
