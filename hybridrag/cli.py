"""HybridRAG command-line interface."""

from __future__ import annotations

import argparse
import logging
import os
import sys

# Load .env (DATABASE_URL, NEO4J_*, LLM endpoint) before anything reads os.getenv.
try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from hybridrag.config import resolve_config
from hybridrag.datasets.loader import prepare_dataset
from hybridrag.runner import run_benchmark


def _add_common(p):
    p.add_argument("--dataset", default="hotpotqa")
    p.add_argument("--questions", default=None)
    p.add_argument("--vector", nargs="+", default=None, help="vector backends (pgvector qdrant chroma memory)")
    p.add_argument("--graph", nargs="+", default=None, help="graph backends (neo4j networkx)")
    p.add_argument("--llms", nargs="+", default=None)
    p.add_argument("--modes", nargs="+", default=None,
                   help="vector graph hybrid bm25 closed_book")
    p.add_argument("--router", default="none", choices=["none", "rules", "llm", "oracle"])
    p.add_argument("--router-model", dest="router_model", default=None)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--text-weight", dest="text_weight", type=float, default=None)
    p.add_argument("--max-questions", dest="max_questions", type=int, default=None)
    p.add_argument("--judge", default=None)
    p.add_argument("--no-embedding-score", dest="no_embedding_score", action="store_true")
    p.add_argument("--out", default=None)


def build_parser():
    p = argparse.ArgumentParser(prog="hybridrag")
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare", help="download/normalize a dataset")
    pp.add_argument("--dataset", required=True)
    pp.add_argument("--num-questions", dest="num_questions", type=int, default=100)
    pp.add_argument("--seed", type=int, default=1337)

    pb = sub.add_parser("bench", help="run the benchmark")
    _add_common(pb)

    pr = sub.add_parser("report", help="regenerate the report from a CSV")
    pr.add_argument("csv")

    sub.add_parser("smoke", help="offline end-to-end smoke test (no services/network)")

    p.add_argument("--log-level", default="INFO")
    return p


def _smoke() -> int:
    """Run the entire pipeline offline on the tiny synthetic dataset."""
    os.environ["HYBRIDRAG_FAKE_EMBED"] = "1"
    os.environ["HYBRIDRAG_FAKE_LLM"] = "1"
    prepare_dataset("synthetic")

    class A:
        dataset = "synthetic"
        questions = os.path.join("data", "synthetic_questions.json")
        vector = ["memory"]
        graph = ["networkx"]
        llms = ["stub"]
        modes = ["vector", "graph", "hybrid", "bm25", "closed_book"]
        router = "rules"
        router_model = None
        out = os.path.join("results", "smoke.csv")
        limit = 3
        text_weight = 0.3
        max_questions = None
        judge = None
        no_embedding_score = False

    cfg = resolve_config(A())
    run_benchmark(cfg)
    print("\nSMOKE OK — wrote results/smoke.csv and results/report.md")
    return 0


def main(argv=None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, str(args.log_level).upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if args.cmd == "prepare":
        prepare_dataset(args.dataset, args.num_questions, args.seed)
        return 0
    if args.cmd == "bench":
        cfg = resolve_config(args)
        out = run_benchmark(cfg)
        print(f"\nDone. Results: {out}")
        return 0
    if args.cmd == "report":
        from hybridrag.report import write_report
        import csv as _csv
        from hybridrag.config import BenchConfig
        with open(args.csv, newline="", encoding="utf-8") as f:
            rows = list(_csv.DictReader(f))
        # Reconstruct a minimal config from the CSV for labels.
        ds = rows[0]["dataset"] if rows else "unknown"
        cfg = BenchConfig(
            dataset=ds, questions_path="", output_path=args.csv,
            vector_backends=sorted({r["vector_backend"] for r in rows if r.get("vector_backend")}),
            graph_backends=sorted({r["graph_backend"] for r in rows if r.get("graph_backend")}),
            llms=sorted({r["llm_model"] for r in rows if r.get("llm_model")}),
            modes=sorted({r["mode"] for r in rows if r.get("mode")}),
            router="none",
        )
        print("Wrote", write_report(rows, cfg))
        return 0
    if args.cmd == "smoke":
        return _smoke()
    return 1


if __name__ == "__main__":
    sys.exit(main())
