"""
Dependency-free entity extraction for graph building.

A lightweight regex extractor (capitalised spans, acronyms, numbers-with-units) with NO
heavy imports, so the in-memory graph backend needs no LLM. A real deployment can swap in
an LLM extractor; this keeps the offline path working and deterministic.
"""

from __future__ import annotations

import re
from typing import Dict, List

# Multi-word capitalised spans (names, orgs, titles) and all-caps acronyms.
_CAP_SPAN = re.compile(r"\b[A-Z][a-zA-Z0-9]+(?:\s+[A-Z][a-zA-Z0-9]+)*\b")
_ACRONYM = re.compile(r"\b[A-Z]{2,6}\b")
_YEAR = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")

_STOP_CAP = {"The", "A", "An", "This", "That", "These", "Those", "It", "He", "She", "They"}


def extract_entities(content: str, limit: int = 20) -> List[Dict[str, str]]:
    """Return up to ``limit`` {name, type} entity dicts from one chunk of text."""
    seen, out = set(), []

    def add(name: str, etype: str):
        name = name.strip()
        key = name.lower()
        if name and key not in seen and name not in _STOP_CAP:
            seen.add(key)
            out.append({"name": name, "type": etype})

    for m in _CAP_SPAN.findall(content or ""):
        # Strip a leading stop word ("The Beatles" -> keep; "This Company" -> drop lead).
        words = m.split()
        if words and words[0] in _STOP_CAP and len(words) > 1:
            m = " ".join(words[1:])
        add(m, "ENTITY")
        if len(out) >= limit:
            return out
    for m in _ACRONYM.findall(content or ""):
        add(m, "ACRONYM")
        if len(out) >= limit:
            return out
    for m in _YEAR.findall(content or ""):
        add(m, "YEAR")
        if len(out) >= limit:
            return out
    return out
