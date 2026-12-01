"""Unit tests for HybridRAG core logic (all offline, no services)."""

import os

import pytest

os.environ.setdefault("HYBRIDRAG_FAKE_EMBED", "1")

from hybridrag import embeddings, scoring
from hybridrag.bm25 import BM25Index
from hybridrag.graphstores.entities import extract_entities
from hybridrag.graphstores.networkx_store import NetworkXGraphStore
from hybridrag.query_types import classify
from hybridrag.retrieval import _rrf, build_context, run_closed_book
from hybridrag.router import route_rules
from hybridrag.stats import bootstrap_ci, mcnemar
from hybridrag.text import normalize_answer
from hybridrag.types import Chunk, RetrievalResult, RetrievedDoc
from hybridrag.vectorstores import create_vector_store


def _chunks():
    data = [
        ("c1", "FINRA Rule 2111 governs suitability for broker dealers.", "finra.md"),
        ("c2", "The SEC oversees Regulation NMS for market structure.", "sec.md"),
        ("c3", "Christopher Nolan directed Inception and Interstellar.", "nolan.md"),
    ]
    return [Chunk(chunk_id=i, doc_id=i, content=c, source=s, embedding=embeddings.embed(c))
            for i, c, s in data]


# ---- embeddings ----
def test_embed_deterministic_and_normalized():
    a = embeddings.embed("hello world")
    b = embeddings.embed("hello world")
    assert a == b
    assert abs(sum(x * x for x in a) - 1.0) < 1e-6


# ---- vector store (memory) ----
def test_memory_vector_search_ranks_relevant_first():
    vs = create_vector_store("memory")
    vs.initialize()
    vs.add_chunks(_chunks())
    hits = vs.vector_search(embeddings.embed("FINRA suitability rule"), limit=3)
    assert hits[0].source == "finra.md"
    assert vs.count() == 3


# ---- bm25 ----
def test_bm25_ranks_and_empty():
    idx = BM25Index(_chunks())
    hits = idx.search("FINRA suitability broker", limit=3)
    assert hits and hits[0].source == "finra.md"
    assert idx.search("zzqq", limit=3) == []
    assert BM25Index([]).search("x", limit=3) == []


# ---- graph store (networkx / mini fallback) ----
def test_networkx_graph_build_and_search(tmp_path):
    g = NetworkXGraphStore(path=str(tmp_path / "g.pkl"))
    g.initialize()
    for c in _chunks():
        g.add_episode(c)
    st = g.statistics()
    assert st["episodes"] == 3 and st["entities"] >= 1
    hits = g.search("Who directed Inception?", limit=3)
    assert hits and hits[0].source == "nolan.md"
    g.close()
    # reload persists
    g2 = NetworkXGraphStore(path=str(tmp_path / "g.pkl"))
    g2.initialize()
    assert g2.statistics()["episodes"] == 3


def test_entity_extraction():
    ents = extract_entities("Christopher Nolan directed Inception in 2010 for FINRA.")
    names = {e["name"] for e in ents}
    assert any("Nolan" in n for n in names)
    assert "2010" in names
    assert "FINRA" in names


# ---- rrf fusion ----
def test_rrf_merges_and_dedups():
    a = [RetrievedDoc(chunk_id="x", content="x"), RetrievedDoc(chunk_id="y", content="y")]
    b = [RetrievedDoc(chunk_id="x", content="x"), RetrievedDoc(chunk_id="z", content="z")]
    merged = _rrf([a, b], limit=3)
    assert merged[0].chunk_id == "x"  # appears in both -> top
    assert {d.chunk_id for d in merged} == {"x", "y", "z"}


# ---- context budget ----
def test_context_budget_capped():
    docs = [RetrievedDoc(chunk_id=str(i), content="A" * 2000, title="d") for i in range(10)]
    ctx = build_context(RetrievalResult("vector", docs), max_chars=3000)
    assert len(ctx) <= 3000 + len(" ...")


def test_closed_book_empty():
    r = run_closed_book()
    assert r.num_docs == 0 and r.latency_ms == 0.0


# ---- scoring ----
def test_scoring_em_f1_recall():
    assert scoring.exact_match("The Cat", "cat") == 1.0
    assert 0 < scoring.token_f1("a quick brown fox", "quick brown dog") < 1
    res = RetrievalResult("vector", [RetrievedDoc(chunk_id="1", content="x", source="finra.md")])
    hit, rank, multi = scoring.recall_at_k(res, ["finra.md", "missing.md"])
    assert hit == 1 and rank == 1 and multi == 0.5
    assert scoring.recall_at_k(res, []) == (None, None, None)


def test_normalize_answer():
    assert normalize_answer("The, Cat!") == "cat"


# ---- query types + router ----
def test_query_types():
    assert classify("Compare France and Germany") == "comparison"
    assert classify("What are the main themes overall?") == "global"
    assert classify("some q", num_gold=2) == "multi_hop"
    assert classify("what is photosynthesis") == "single_hop"


def test_router_rules_maps_types():
    assert route_rules("what is X") == "vector"
    assert route_rules("Compare A and B") == "graph"
    assert route_rules("main themes overall") == "hybrid"


# ---- stats ----
def test_router_oracle_is_upper_bound_and_regret_nonnegative():
    """Oracle must be >= every static mode and >= the router, so regret >= 0."""
    import re
    from hybridrag.config import BenchConfig
    from hybridrag.report import _router_section

    def row(mode, qid, f1, routed="", gb=""):
        return {"vector_backend": "pgvector", "graph_backend": gb, "mode": mode,
                "llm_model": "m", "question_id": qid, "routed_mode": routed,
                "token_f1": f1, "exact_match": 0.0}

    # Router picks a suboptimal mode on q2 (picks vector 0.1 when graph 0.9 is best).
    rows = [
        row("vector", "q1", 0.8, routed="vector"), row("graph", "q1", 0.2, gb="networkx"),
        row("hybrid", "q1", 0.5, gb="networkx"),
        row("vector", "q2", 0.1, routed="vector"), row("graph", "q2", 0.9, gb="networkx"),
        row("hybrid", "q2", 0.6, gb="networkx"),
    ]
    cfg = BenchConfig(dataset="x", questions_path="", vector_backends=["pgvector"],
                      graph_backends=["networkx"], llms=["m"], modes=["vector", "graph", "hybrid"],
                      router="rules")
    md = _router_section(rows, cfg)
    oracle = float(re.search(r"oracle\*\* \| \*\*([\d.]+)", md).group(1))
    regret = float(re.search(r"Regret \(oracle - router\): ([-\d.]+)", md).group(1))
    # oracle = mean(max per q) = mean(0.8, 0.9) = 0.85; router = mean(0.8, 0.1) = 0.45
    assert abs(oracle - 0.85) < 1e-6
    assert regret >= 0.0
    assert abs(regret - 0.40) < 1e-6


def test_bootstrap_and_mcnemar():
    m, lo, hi = bootstrap_ci([1.0, 1.0, 0.0, 1.0], resamples=500)
    assert abs(m - 0.75) < 1e-9 and lo <= m <= hi
    b, c, p = mcnemar([True, False, True, False], [False, False, True, True])
    assert b == 1 and c == 1 and p is not None
    assert mcnemar([True], [True]) == (0, 0, None)
    with pytest.raises(ValueError):
        mcnemar([True], [True, False])
