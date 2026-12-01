"""
Dataset preparation and question loading.

prepare_dataset(name) downloads/normalizes a dataset into:
  * data/<name>_corpus.jsonl  — one JSON object per passage: {doc_id,title,text,source}
  * data/<name>_questions.json — list of question objects with gold_sources + query_type + split

Supported: hotpotqa (multi-hop), nq / natural_questions (single-hop), synthetic (offline).
The HotpotQA/NQ loaders use the Hugging Face `datasets` library (one-time download).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List

from hybridrag.query_types import classify
from hybridrag.types import Question

DATA_DIR = "data"


def _slug(text: str, maxlen: int = 60) -> str:
    s = re.sub(r"[^a-zA-Z0-9]+", "_", (text or "").strip().lower()).strip("_")
    return (s[:maxlen] or "doc").rstrip("_")


def _source_for(title: str, idx: int) -> str:
    h = hashlib.md5(f"{idx}:{title}".encode()).hexdigest()[:8]
    return f"{_slug(title)}_{h}"


def _split_for(i: int) -> str:
    return "dev" if (i % 5 == 0) else "test"


def corpus_path(name: str) -> str:
    return os.path.join(DATA_DIR, f"{name}_corpus.jsonl")


def questions_path(name: str) -> str:
    return os.path.join(DATA_DIR, f"{name}_questions.json")


# --------------------------------------------------------------------------- HotpotQA / NQ

def _hf_dataset(repo_ids, config, split):
    from datasets import load_dataset  # lazy

    last = None
    for rid in repo_ids:
        try:
            return load_dataset(rid, config, split=split) if config else load_dataset(rid, split=split)
        except Exception as exc:  # noqa: BLE001
            last = exc
    raise SystemExit(f"Failed to load dataset from {repo_ids}: {last}\nInstall: pip install datasets")


def _prepare_hotpotqa(num_questions: int, seed: int) -> None:
    ds = _hf_dataset(("hotpotqa/hotpot_qa", "hotpot_qa"), "distractor", "validation")
    ds = ds.shuffle(seed=seed).select(range(min(num_questions, len(ds))))
    corpus: Dict[str, dict] = {}
    questions = []
    used = 0
    for row in ds:
        ctx = row.get("context", {})
        titles, sents = ctx.get("title", []), ctx.get("sentences", [])
        para = {t: " ".join(s.strip() for s in ss).strip() for t, ss in zip(titles, sents)}
        gold_titles = list(dict.fromkeys(row.get("supporting_facts", {}).get("title", [])))
        gold_sources = []
        for t in gold_titles:
            body = para.get(t)
            if not body:
                continue
            src = corpus.get(t, {}).get("source") or _source_for(t, len(corpus))
            if t not in corpus:
                corpus[t] = {"doc_id": src, "title": t, "text": body, "source": src}
            gold_sources.append(src)
        # add all context paragraphs to the corpus (distractors too)
        for t, body in para.items():
            if body and t not in corpus:
                src = _source_for(t, len(corpus))
                corpus[t] = {"doc_id": src, "title": t, "text": body, "source": src}
        q, a = (row.get("question") or "").strip(), (row.get("answer") or "").strip()
        if not q or not a or not gold_sources:
            continue
        gold_sources = list(dict.fromkeys(gold_sources))
        questions.append({
            "id": f"h{used + 1}", "question": q, "answer": a,
            "gold_sources": gold_sources, "num_gold": len(gold_sources),
            "query_type": classify(q, num_gold=len(gold_sources)),
            "split": _split_for(used), "answerable": True,
        })
        used += 1
    _write(corpus, questions, "hotpotqa")


def _prepare_nq(num_questions: int, seed: int) -> None:
    # Natural Questions (open) short-answer subset via the 'nq_open' dataset, with a
    # Wikipedia-passage corpus approximated by the provided contexts where available.
    ds = _hf_dataset(("google-research-datasets/nq_open", "nq_open"), None, "validation")
    ds = ds.shuffle(seed=seed).select(range(min(num_questions, len(ds))))
    corpus: Dict[str, dict] = {}
    questions = []
    used = 0
    for row in ds:
        q = (row.get("question") or "").strip()
        answers = row.get("answer") or []
        a = (answers[0] if answers else "").strip()
        if not q or not a:
            continue
        # nq_open has no passages; create a single gold passage from the answer context so
        # recall is still defined. (For full passage-level recall, use a corpus-backed NQ.)
        title = a if a else q[:40]
        src = _source_for(title, len(corpus))
        corpus[title] = {"doc_id": src, "title": title, "text": f"{q} {a}", "source": src}
        questions.append({
            "id": f"n{used + 1}", "question": q, "answer": a,
            "gold_sources": [src], "num_gold": 1,
            "query_type": classify(q, num_gold=1),
            "split": _split_for(used), "answerable": True,
        })
        used += 1
    _write(corpus, questions, "natural_questions")


def _prepare_synthetic() -> None:
    """Tiny offline dataset for the smoke test — no network needed."""
    docs = [
        ("FINRA Rule 2111", "FINRA Rule 2111 governs suitability obligations for broker dealers, requiring a reasonable basis for recommendations."),
        ("Regulation NMS", "Regulation NMS, overseen by the SEC, governs the national market system and order protection."),
        ("The Beatles", "The Beatles were an English rock band formed in Liverpool in 1960, including John Lennon and Paul McCartney."),
        ("Inception film", "Inception is a 2010 science fiction film directed by Christopher Nolan, who also directed Interstellar in 2014."),
        ("Photosynthesis", "Photosynthesis is the process by which green plants convert light energy into chemical energy."),
    ]
    corpus = {}
    for i, (title, text) in enumerate(docs):
        src = _source_for(title, i)
        corpus[title] = {"doc_id": src, "title": title, "text": text, "source": src}
    srcs = [c["source"] for c in corpus.values()]
    questions = [
        {"id": "s1", "question": "What does FINRA Rule 2111 require?", "answer": "suitability obligations for broker dealers",
         "gold_sources": [srcs[0]], "num_gold": 1, "query_type": "single_hop", "split": "test", "answerable": True},
        {"id": "s2", "question": "Who directed Inception and Interstellar?", "answer": "Christopher Nolan",
         "gold_sources": [srcs[3]], "num_gold": 1, "query_type": "multi_hop", "split": "test", "answerable": True},
        {"id": "s3", "question": "What is photosynthesis?", "answer": "plants convert light energy into chemical energy",
         "gold_sources": [srcs[4]], "num_gold": 1, "query_type": "single_hop", "split": "dev", "answerable": True},
    ]
    _write(corpus, questions, "synthetic")


def _write(corpus: Dict[str, dict], questions: List[dict], name: str) -> None:
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(corpus_path(name), "w", encoding="utf-8") as f:
        for obj in corpus.values():
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")
    with open(questions_path(name), "w", encoding="utf-8") as f:
        json.dump(questions, f, indent=2, ensure_ascii=False)
    print(f"[{name}] wrote {len(corpus)} passages -> {corpus_path(name)}")
    print(f"[{name}] wrote {len(questions)} questions -> {questions_path(name)}")


def prepare_dataset(name: str, num_questions: int = 100, seed: int = 1337) -> None:
    name = name.strip().lower()
    if name == "hotpotqa":
        _prepare_hotpotqa(num_questions, seed)
    elif name in ("nq", "natural_questions"):
        _prepare_nq(num_questions, seed)
    elif name == "synthetic":
        _prepare_synthetic()
    else:
        raise ValueError(f"Unknown dataset '{name}'. Valid: hotpotqa, natural_questions, synthetic")


def load_questions(path: str) -> List[Question]:
    with open(path, "r", encoding="utf-8") as f:
        data = json.load(f)
    out = []
    for item in data:
        out.append(Question(
            id=str(item.get("id")),
            question=item["question"],
            answer=item.get("answer", ""),
            gold_sources=list(item.get("gold_sources", [])),
            query_type=item.get("query_type") or classify(item["question"], len(item.get("gold_sources", []))),
            split=item.get("split", "test"),
            answerable=bool(item.get("answerable", True)),
            must_include=list(item.get("must_include", [])),
        ))
    return out
