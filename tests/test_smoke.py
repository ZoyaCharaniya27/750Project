"""End-to-end smoke test: the full pipeline on the synthetic dataset, offline."""

import csv
import os


def test_smoke_pipeline(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    from hybridrag.cli import _smoke

    assert _smoke() == 0
    csv_path = os.path.join("results", "smoke.csv")
    assert os.path.exists(csv_path)
    assert os.path.exists(os.path.join("results", "report.md"))

    with open(csv_path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    # 3 questions x 5 modes = 15 rows.
    assert len(rows) == 15
    modes = {r["mode"] for r in rows}
    assert modes == {"vector", "graph", "hybrid", "bm25", "closed_book"}
    # Retrieval modes find the gold passage; closed_book does not.
    vec = [r for r in rows if r["mode"] == "vector"]
    assert all(r["recall_at_k"] == "1" for r in vec)
    cb = [r for r in rows if r["mode"] == "closed_book"]
    assert all(r["recall_at_k"] == "0" for r in cb)
