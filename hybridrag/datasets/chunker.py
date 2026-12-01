"""Sentence-aware chunking (default ~512 tokens, 64 overlap), approximated by words."""

from __future__ import annotations

import re
from typing import List

_SENT = re.compile(r"(?<=[.!?])\s+")


def chunk_text(text: str, target_words: int = 350, overlap_words: int = 45) -> List[str]:
    """Split text into overlapping chunks on sentence boundaries.

    ~350 words ≈ ~512 tokens for English prose. Short texts return a single chunk.
    """
    text = (text or "").strip()
    if not text:
        return []
    sentences = _SENT.split(text)
    chunks, cur, cur_len = [], [], 0
    for sent in sentences:
        w = len(sent.split())
        if cur and cur_len + w > target_words:
            chunks.append(" ".join(cur))
            # start next chunk with an overlap tail
            tail, tlen = [], 0
            for s in reversed(cur):
                tail.insert(0, s)
                tlen += len(s.split())
                if tlen >= overlap_words:
                    break
            cur, cur_len = list(tail), tlen
        cur.append(sent)
        cur_len += w
    if cur:
        chunks.append(" ".join(cur))
    return chunks
