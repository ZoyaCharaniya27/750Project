"""
Markdown report: overall accuracy with CIs, breakdowns by mode / vector / graph /
vector×graph combination / query-type, retrieval recall, latency, and router regret.
"""

from __future__ import annotations

import os
from collections import defaultdict
from statistics import mean
from typing import Any, Dict, List

from hybridrag.stats import bootstrap_ci
from hybridrag.types import RETRIEVAL_MODES


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return float("nan")


def _avg(vals):
    v = [x for x in vals if x == x]
    return mean(v) if v else float("nan")


def _fmt(x):
    return "n/a" if x != x else f"{x:.3f}"


def _primary(row) -> float:
    """Primary accuracy signal: token_f1 (short-answer), falls back to exact_match."""
    f1 = _f(row.get("token_f1"))
    return f1 if f1 == f1 else _f(row.get("exact_match"))


def _group(rows, key) -> str:
    g = defaultdict(list)
    for r in rows:
        g[str(r.get(key, ""))].append(_primary(r))
    out = [f"| {key} | n | avg F1 | 95% CI |", "|---|---|---|---|"]
    for name, vals in sorted(g.items(), key=lambda kv: -_avg(kv[1])):
        m, lo, hi = bootstrap_ci(vals)
        out.append(f"| {name or '(none)'} | {len(vals)} | {_fmt(m)} | [{_fmt(lo)}, {_fmt(hi)}] |")
    return "\n".join(out) + "\n"


def _combo(rows) -> str:
    g = defaultdict(list)
    for r in rows:
        g[(str(r.get("vector_backend", "")), str(r.get("graph_backend", "")))].append(_primary(r))
    out = ["| vector | graph | n | avg F1 | 95% CI |", "|---|---|---|---|---|"]
    for (vb, gb), vals in sorted(g.items(), key=lambda kv: -_avg(kv[1])):
        m, lo, hi = bootstrap_ci(vals)
        out.append(f"| {vb or '(none)'} | {gb or '(none)'} | {len(vals)} | {_fmt(m)} | [{_fmt(lo)}, {_fmt(hi)}] |")
    return "\n".join(out) + "\n"


def _query_type_mode(rows) -> str:
    g = defaultdict(list)
    for r in rows:
        qt = str(r.get("query_type") or "")
        if qt:
            g[(qt, str(r.get("mode", "")))].append(_primary(r))
    out = ["| query type | mode | n | avg F1 | 95% CI |", "|---|---|---|---|---|"]
    for (qt, mode), vals in sorted(g.items(), key=lambda kv: (kv[0][0], -_avg(kv[1]))):
        m, lo, hi = bootstrap_ci(vals)
        out.append(f"| {qt} | {mode} | {len(vals)} | {_fmt(m)} | [{_fmt(lo)}, {_fmt(hi)}] |")
    return "\n".join(out) + "\n"


def _recall(rows, key) -> str:
    g = defaultdict(list)
    for r in rows:
        hit = _f(r.get("recall_at_k"))
        if hit == hit:
            g[str(r.get(key, ""))].append(hit)
    out = [f"| {key} | n | recall@k |", "|---|---|---|"]
    if not g:
        return "\n".join(out) + "\n| (no labelled) | 0 | n/a |\n"
    for name, vals in sorted(g.items(), key=lambda kv: -_avg(kv[1])):
        out.append(f"| {name or '(none)'} | {len(vals)} | {_fmt(_avg(vals))} |")
    return "\n".join(out) + "\n"


def _router_section(rows, config) -> str:
    # Key per (vector_backend, llm, question) — NOT including graph_backend, so a question's
    # vector/graph/hybrid scores all live under the same key and the oracle (best mode per
    # question) is a true upper bound. Graph-dependent modes are collapsed to their best
    # graph-backend score for that mode/question, so oracle >= any single strategy.
    by_mode: Dict[tuple, Dict[str, float]] = defaultdict(dict)
    routed: Dict[tuple, str] = {}
    for r in rows:
        s = _primary(r)
        if s != s:
            continue
        k = (r.get("vector_backend"), r.get("llm_model"), r.get("question_id"))
        mode = r.get("mode")
        # keep the best score for this (key, mode) across graph backends
        prev = by_mode[k].get(mode)
        by_mode[k][mode] = s if prev is None else max(prev, s)
        if r.get("routed_mode"):
            routed[k] = r.get("routed_mode")

    keys = list(by_mode.keys())
    present = [m for m in RETRIEVAL_MODES if any(m in by_mode[k] for k in keys)]
    oracle_vals = []
    for k in keys:
        cand = [by_mode[k][m] for m in present if m in by_mode[k]]
        if cand:
            oracle_vals.append(max(cand))
    oracle = _avg(oracle_vals) if oracle_vals else float("nan")
    out = ["\n## Router analysis\n", f"- Router: **{config.router}**\n",
           "\n### Static baselines vs oracle\n", "| strategy | avg F1 |\n|---|---|\n"]
    for m in present:
        vals = [by_mode[k][m] for k in keys if m in by_mode[k]]
        out.append(f"| always-{m} | {_fmt(_avg(vals))} |\n")
    out.append(f"| **oracle** | **{_fmt(oracle)}** |\n")
    if config.router in ("rules", "llm") and routed:
        # Router score = the chosen mode's score per question (over the same keys), so it is
        # directly comparable to the oracle and regret = oracle - router is always >= 0.
        rvals = [by_mode[k][routed[k]] for k in routed if routed[k] in by_mode.get(k, {})]
        rscore = _avg(rvals) if rvals else float("nan")
        regret = oracle - rscore if (oracle == oracle and rscore == rscore) else float("nan")
        out.append(f"\n### Router ({config.router}) performance\n")
        out.append(f"- Router avg F1: **{_fmt(rscore)}**\n- Oracle avg F1: {_fmt(oracle)}\n")
        out.append(f"- **Regret (oracle - router): {_fmt(regret)}** (lower is better)\n")
    return "".join(out)


def write_report(rows: List[Dict[str, Any]], config) -> str:
    path = os.path.join(os.path.dirname(config.output_path) or ".", "report.md")
    lines = [f"# HybridRAG report — {config.dataset}\n"]
    lines.append(
        f"- Vector backends: {', '.join(config.vector_backends)}\n"
        f"- Graph backends: {', '.join(config.graph_backends)}\n"
        f"- LLMs: {', '.join(config.llms)}\n"
        f"- Modes: {', '.join(config.modes)}\n"
        f"- Router: {config.router}\n"
        f"- Rows: {len(rows)}\n"
    )
    primary = [_primary(r) for r in rows if _primary(r) == _primary(r)]
    if primary:
        m, lo, hi = bootstrap_ci(primary)
        lines.append(f"\n## Overall accuracy\n- **Avg token-F1: {_fmt(m)}** (95% CI [{_fmt(lo)}, {_fmt(hi)}])\n")
    lines.append("\n## By retrieval mode\n")
    lines.append(_group(rows, "mode"))
    lines.append("\n## By vector backend\n")
    lines.append(_group(rows, "vector_backend"))
    gbrows = [r for r in rows if r.get("graph_backend")]
    if gbrows:
        lines.append("\n## By graph backend (graph/hybrid only)\n")
        lines.append(_group(gbrows, "graph_backend"))
        lines.append("\n## By vector × graph combination (graph/hybrid only)\n")
        lines.append(_combo(gbrows))
    lines.append("\n## Accuracy by query type and mode\n")
    lines.append(_query_type_mode(rows))
    lines.append("\n## Retrieval recall@k by mode\n")
    lines.append(_recall(rows, "mode"))
    lines.append(_router_section(rows, config))
    content = "".join(lines)
    with open(path, "w", encoding="utf-8") as f:
        f.write(content)
    return path
