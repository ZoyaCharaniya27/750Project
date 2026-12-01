"""
Answer generation via an OpenAI-compatible endpoint (Ollama / vLLM / OpenAI).

Offline fallback: when HYBRIDRAG_FAKE_LLM=1 (or no endpoint is reachable), a deterministic
stub answers from the context so the smoke test and unit tests run with no model/network.
The stub is NOT a real model; it only exercises the plumbing.
"""

from __future__ import annotations

import os
import time
from typing import Optional

from hybridrag.types import Generation

SYSTEM_PROMPT = (
    "You are a precise assistant. Answer the question using ONLY the provided context when "
    "relevant. If the context lacks the answer, say 'insufficient information'. Be concise."
)


def _fake() -> bool:
    return os.getenv("HYBRIDRAG_FAKE_LLM", "").strip().lower() in ("1", "true", "yes", "on")


def build_prompt(question: str, context: str) -> str:
    if context.strip():
        return (
            f"[CONTEXT]\n{context}\n\n[QUESTION]\n{question}\n\n"
            "Answer using the context above where relevant."
        )
    return f"[QUESTION]\n{question}\n\nNo context available; answer from general knowledge."


def _stub_answer(question: str, context: str) -> str:
    """Deterministic offline stub: echo the first context line, else a canned reply."""
    if context.strip():
        first = context.strip().splitlines()
        # skip the "[n] title" header line if present
        body = first[1] if len(first) > 1 else first[0]
        return body[:160].strip()
    return "insufficient information"


def generate(question: str, context: str, model: str,
             base_url: Optional[str] = None) -> Generation:
    prompt = build_prompt(question, context)
    start = time.perf_counter()
    if _fake():
        ans = _stub_answer(question, context)
        return Generation(answer=ans, latency_ms=(time.perf_counter() - start) * 1000.0,
                          prompt_tokens=len(prompt) // 4, completion_tokens=len(ans) // 4,
                          total_tokens=(len(prompt) + len(ans)) // 4)
    try:
        return _generate_openai(prompt, model, base_url, start)
    except Exception as exc:  # noqa: BLE001
        return Generation(latency_ms=(time.perf_counter() - start) * 1000.0, error=str(exc))


def _generate_openai(prompt: str, model: str, base_url: Optional[str], start: float) -> Generation:
    from openai import OpenAI  # lazy

    base = base_url or os.getenv("LLM_BASE_URL", "http://localhost:11434/v1")
    key = os.getenv("LLM_API_KEY", "ollama")
    client = OpenAI(base_url=base, api_key=key)
    resp = client.chat.completions.create(
        model=model,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": prompt}],
        temperature=0,  # deterministic (protocol rule 2)
    )
    answer = resp.choices[0].message.content or ""
    usage = getattr(resp, "usage", None)
    return Generation(
        answer=answer,
        latency_ms=(time.perf_counter() - start) * 1000.0,
        prompt_tokens=getattr(usage, "prompt_tokens", None),
        completion_tokens=getattr(usage, "completion_tokens", None),
        total_tokens=getattr(usage, "total_tokens", None),
    )


def simple_generate(prompt: str, model: str, base_url: Optional[str] = None) -> str:
    """Bare text-in/text-out used by the LLM router."""
    if _fake():
        return "FACT"
    g = _generate_openai(prompt, model, base_url, 0.0)
    return g.answer
