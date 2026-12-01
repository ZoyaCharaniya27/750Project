"""Answer scoring (EM, token-F1, keyword coverage) and retrieval recall@k."""

from __future__ import annotations

from collections import Counter
from typing import List, Optional, Tuple

from hybridrag.text import normalize_answer, tokenize
from hybridrag.types import RetrievalResult


def exact_match(answer: str, reference: str) -> float:
    return 1.0 if normalize_answer(answer) == normalize_answer(reference) else 0.0


def token_f1(answer: str, reference: str) -> float:
    a = normalize_answer(answer).split()
    r = normalize_answer(reference).split()
    if not a or not r:
        return 0.0
    overlap = sum((Counter(a) & Counter(r)).values())
    if overlap == 0:
        return 0.0
    p, rec = overlap / len(a), overlap / len(r)
    return 2 * p * rec / (p + rec)


def keyword_coverage(answer: str, keywords: List[str]) -> Optional[float]:
    if not keywords:
        return None
    lower = (answer or "").lower()
    covered = sum(1 for k in keywords if k.lower() in lower)
    return covered / len(keywords)


def _source_matches(record_source: str, gold: str) -> bool:
    if not record_source or not gold:
        return False
    rs = record_source.replace("\\", "/").strip().lower()
    g = gold.replace("\\", "/").strip().lower()
    if rs == g or rs.endswith("/" + g) or g.endswith("/" + rs):
        return True
    return rs.rsplit("/", 1)[-1] == g.rsplit("/", 1)[-1]


def recall_at_k(result: RetrievalResult, gold_sources) -> Tuple[Optional[int], Optional[int], Optional[float]]:
    """(hit, rank_of_first_gold, multi_hop_recall) over one or more gold passages."""
    if not gold_sources:
        return None, None, None
    if isinstance(gold_sources, str):
        gold_sources = [gold_sources]
    golds = [g for g in gold_sources if g]
    if not golds:
        return None, None, None
    found = {}
    for i, d in enumerate(result.docs, start=1):
        for g in golds:
            if g not in found and _source_matches(d.source, g):
                found[g] = i
    if not found:
        return 0, None, 0.0
    return 1, min(found.values()), len(found) / len(golds)
