"""Dependency-free text helpers shared across retrieval, scoring, and classification."""

from __future__ import annotations

import re
from typing import List

_WORD_RE = re.compile(r"[a-z0-9]+")

# Small stop list; used for query-term extraction and lexical scoring.
STOP_WORDS = frozenset(
    "a an the of in on at to for from by with and or is are was were be been being "
    "that this it as it its their them they has have had not but if then than "
    "about after also can does how into there these those what when where which who "
    "why would".split()
)


def tokenize(text: str) -> List[str]:
    """Lowercase alphanumeric tokens."""
    return _WORD_RE.findall((text or "").lower())


def content_terms(text: str, min_len: int = 3) -> List[str]:
    """De-duplicated content tokens (stop words and short tokens removed)."""
    seen, out = set(), []
    for t in tokenize(text):
        if len(t) >= min_len and t not in STOP_WORDS and t not in seen:
            seen.add(t)
            out.append(t)
    return out


def normalize_answer(text: str) -> str:
    """SQuAD-style normalization for exact match / F1: lowercase, strip articles/punct."""
    s = (text or "").lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9 ]", " ", s)
    return " ".join(s.split())
