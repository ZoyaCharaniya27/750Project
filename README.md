# HybridRAG

A hybrid **vector + graph** Retrieval-Augmented Generation benchmark, built to a focused
scope to answer one question: **when does graph structure pay off, and can a router capture
that benefit automatically?**

It builds **one shared chunk set** per dataset and serves it through three retrieval modes,
with swappable vector and graph backends and a per-query router — so *retrieval mode is the
only variable* in a comparison.

## Scope

| Axis | Choices |
|---|---|
| **Datasets** (2) | HotpotQA (multi-hop, graph-favoring) · Natural Questions (single-hop, vector-favoring) |
| **Vector DBs** (3) | pgvector · Qdrant · Chroma |
| **Graph DBs** (2) | Neo4j · NetworkX (in-memory, no server) |
| **LLMs** (3) | any three Ollama / OpenAI-compatible models |
| **Retrieval modes** (3) | `vector` · `graph` · `hybrid` (fused, RRF k=60) |
| **Router** | R0 static · R1 rules · R3 LLM · oracle (regret vs oracle) |
| **Baselines** | `closed_book` (contamination check) · `bm25` (lexical floor) |

This is a deliberately scaled-down slice of the full "Hybrid Vector + Graph RAG" design
plan. Explicitly **out of scope** (future work): LightRAG as the engine, RAGAS, 5+ datasets,
LightRAG `local`/`global`/`mix` sub-modes, R2 classifier / R4 fallback, cost-$ ledger,
Microsoft GraphRAG / HippoRAG reference systems.

## Design rules it follows (from the plan)

- **One shared index** — vector and graph are built from the *same chunks*, so only the
  retrieval mode varies.
- **Strong baselines** — BM25 and closed-book are reported, so graph wins are not inflated.
- **Shared context-token cap** across all modes, so comparisons aren't comparisons of
  context length.
- **Dev/test split** (20/80), never tune on test.
- **Statistical rigor** — bootstrap 95% CIs and paired McNemar tests.
- **Query-type breakdown** — accuracy per query type, not just the dataset mean.
- **Graph-quality gate** — answer-entity coverage before trusting graph-mode results.

## Quick start

```bash
pip install -r requirements.txt
cp .env.example .env            # set DATABASE_URL, NEO4J_*, LLM endpoint

# offline smoke test — no services, no network:
python -m hybridrag.cli smoke

# full flow (needs services):
python -m hybridrag.cli prepare --dataset hotpotqa --num-questions 100
python -m hybridrag.cli index   --dataset hotpotqa --vector pgvector --graph networkx
python -m hybridrag.cli bench   --dataset hotpotqa --vector pgvector --graph networkx neo4j \
    --llms mistral llama3 --modes vector graph hybrid --router rules --out results/hotpotqa.csv
python -m hybridrag.cli report  results/hotpotqa.csv
```

## Status

Core logic is unit-tested offline (`pytest tests/`). Live runs (real DBs, Ollama, dataset
downloads) run on a machine with those services; the sandbox verifies logic only.
