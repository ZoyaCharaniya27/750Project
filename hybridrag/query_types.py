"""
Rule-based query-type classification (design plan RQ2: accuracy by query type).

Assigns one of single_hop / multi_hop / comparison / temporal / global per question.
A dataset-provided type is preferred; otherwise rules + gold-passage count decide.
"""

from __future__ import annotations

import re
from typing import Optional

from hybridrag.types import QUERY_TYPES

_COMPARISON = re.compile(
    r"\b(compare|compared|comparison|both|same|different|differ|versus|vs\.?|"
    r"more than|less than|greater|fewer|which .* or )\b",
    re.IGNORECASE,
)
_GLOBAL = re.compile(
    r"\b(overall|main theme|themes|across the|throughout|in general|summar(y|ize|ise)|"
    r"overview|common|trend|patterns?)\b",
    re.IGNORECASE,
)
_TEMPORAL = re.compile(
    r"\b(when|before|after|earliest|latest|first|last|during|year|date|how long|"
    r"older|younger|recent)\b",
    re.IGNORECASE,
)
_MULTIHOP_HINT = re.compile(
    r"\b(whose|who (also|then)|that (was|is|were)|which was|of the .* that|the .* of the )\b",
    re.IGNORECASE,
)
_CAP_SPAN = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*")


def classify(question: str, num_gold: int = 0, explicit: Optional[str] = None) -> str:
    if explicit:
        e = str(explicit).strip().lower().replace("-", "_")
        if e in QUERY_TYPES:
            return e
        if e in ("bridge", "2hop", "multihop"):
            return "multi_hop"

    q = question or ""
    if _COMPARISON.search(q):
        return "comparison"
    if _GLOBAL.search(q):
        return "global"
    if num_gold >= 2:
        return "multi_hop"
    if _MULTIHOP_HINT.search(q):
        return "multi_hop"
    spans = _CAP_SPAN.findall(re.sub(r"^\s*\w+\b", "", q))
    if len({s.strip() for s in spans}) >= 2:
        return "multi_hop"
    if _TEMPORAL.search(q):
        return "temporal"
    return "single_hop"
