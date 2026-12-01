"""
Benchmark runner.

For each vector backend × graph backend × question × mode × LLM: run retrieval (shared
context budget), generate, score, and emit one CSV row. Graph-dependent modes (graph,
hybrid) run once per graph backend; others run once (no graph). A live router picks one
mode per question but all routable modes still run, so the report has a real oracle.
"""

from __future__ import annotations

import csv
import logging
import os
from typing import Any, Dict, List, Optional

from hybridrag import embeddings, generator, retrieval, scoring
from hybridrag.bm25 import BM25Index
from hybridrag.config import BenchConfig
from hybridrag.datasets.loader import corpus_path, load_questions
from hybridrag.graphstores import create_graph_store
from hybridrag.indexer import build_chunks, index_graph, index_vector
from hybridrag.router import choose_mode
from hybridrag.types import ALL_MODES, Question
from hybridrag.vectorstores import create_vector_store

logger = logging.getLogger(__name__)

GRAPH_DEPENDENT = ("graph", "hybrid")

CSV_FIELDS = [
    "dataset", "vector_backend", "graph_backend", "mode", "routed_mode",
    "question_id", "question", "query_type", "split", "llm_model",
    "retrieval_latency_ms", "generation_latency_ms", "num_docs",
    "gold_source", "num_gold", "recall_at_k", "relevant_rank", "multi_hop_recall",
    "exact_match", "token_f1", "keyword_coverage",
    "prompt_tokens", "completion_tokens", "total_tokens",
    "answer", "expected", "error",
]


def run_benchmark(config: BenchConfig) -> str:
    config.validate()
    questions = load_questions(config.questions_path)
    if config.max_questions:
        questions = questions[: config.max_questions]

    logger.info(
        "Benchmark: dataset=%s vector=%s graph=%s llms=%s modes=%s router=%s questions=%d",
        config.dataset, config.vector_backends, config.graph_backends,
        config.llms, config.modes, config.router, len(questions),
    )

    # Build the shared chunk set once (from the prepared corpus).
    chunks = build_chunks(corpus_path(config.dataset))
    logger.info("Shared chunk set: %d chunks.", len(chunks))

    bm25 = BM25Index(chunks) if "bm25" in config.modes else None

    rows: List[Dict[str, Any]] = []
    for vname in config.vector_backends:
        vstore = create_vector_store(vname, dimension=config.dimension)
        try:
            index_vector(vstore, chunks)
            # Build each requested graph backend from the SAME chunks.
            gstores = {}
            if set(GRAPH_DEPENDENT).intersection(config.modes):
                for gname in config.graph_backends:
                    g = create_graph_store(gname)
                    index_graph(g, chunks)
                    gstores[gname] = g
            try:
                _run_vector_backend(config, vname, vstore, gstores, bm25, questions, rows)
            finally:
                for g in gstores.values():
                    try:
                        g.close()
                    except Exception:  # noqa: BLE001
                        pass
        finally:
            vstore.close()

    _write_csv(rows, config.output_path)
    logger.info("Wrote %d rows to %s", len(rows), config.output_path)

    try:
        from hybridrag.report import write_report
        path = write_report(rows, config)
        logger.info("Wrote report to %s", path)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Report failed: %s", exc)
    return config.output_path


def _run_vector_backend(config, vname, vstore, gstores, bm25, questions, rows):
    for q in questions:
        emb = embeddings.embed(q.question)
        chosen = ""
        if config.router in ("rules", "llm"):
            chosen = choose_mode(
                config.router, q.question, config.router_model,
                generate_fn=generator.simple_generate,
            )
            logger.info("ROUTE | %s | router=%s -> %s", q.id, config.router, chosen.upper())

        for mode in config.modes:
            routed = chosen if mode == chosen else ""
            graph_names = list(gstores.keys()) if (mode in GRAPH_DEPENDENT and gstores) else [""]
            for gname in graph_names:
                res = _retrieve(mode, vstore, gstores.get(gname), bm25, emb, q.question, config.limit)
                context = retrieval.build_context(res, config.context_chars)
                hit, rank, multi = scoring.recall_at_k(res, q.gold_sources)
                for model in config.llms:
                    gen = generator.generate(q.question, context, model)
                    rows.append(_row(config, vname, gname, mode, routed, q, model, res, gen, hit, rank, multi))


def _retrieve(mode, vstore, gstore, bm25, emb, question, limit):
    if mode == "vector":
        return retrieval.run_vector(vstore, emb, limit)
    if mode == "graph":
        return retrieval.run_graph(gstore, question, limit)
    if mode == "hybrid":
        return retrieval.run_hybrid(vstore, gstore, emb, question, limit)
    if mode == "bm25":
        return retrieval.run_bm25(bm25, question, limit)
    if mode == "closed_book":
        return retrieval.run_closed_book()
    r = retrieval.RetrievalResult(mode)
    r.error = f"unknown_mode:{mode}"
    return r


def _row(config, vname, gname, mode, routed, q: Question, model, res, gen, hit, rank, multi):
    errs = "; ".join(e for e in (res.error, gen.error) if e)
    f1 = scoring.token_f1(gen.answer, q.answer) if q.answer else None
    em = scoring.exact_match(gen.answer, q.answer) if q.answer else None
    kw = scoring.keyword_coverage(gen.answer, q.must_include)
    return {
        "dataset": config.dataset, "vector_backend": vname, "graph_backend": gname,
        "mode": mode, "routed_mode": routed, "question_id": q.id,
        "question": q.question, "query_type": q.query_type, "split": q.split,
        "llm_model": model,
        "retrieval_latency_ms": round(res.latency_ms, 2),
        "generation_latency_ms": round(gen.latency_ms, 2),
        "num_docs": res.num_docs,
        "gold_source": q.gold_source or "", "num_gold": len(q.gold_sources),
        "recall_at_k": "" if hit is None else hit,
        "relevant_rank": "" if rank is None else rank,
        "multi_hop_recall": "" if multi is None else round(multi, 4),
        "exact_match": "" if em is None else em,
        "token_f1": "" if f1 is None else round(f1, 4),
        "keyword_coverage": "" if kw is None else round(kw, 4),
        "prompt_tokens": gen.prompt_tokens if gen.prompt_tokens is not None else "",
        "completion_tokens": gen.completion_tokens if gen.completion_tokens is not None else "",
        "total_tokens": gen.total_tokens if gen.total_tokens is not None else "",
        "answer": (gen.answer or "").replace("\r", " ").replace("\n", " "),
        "expected": (q.answer or "").replace("\r", " ").replace("\n", " "),
        "error": errs,
    }


def _write_csv(rows, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=CSV_FIELDS, restval="", extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)
