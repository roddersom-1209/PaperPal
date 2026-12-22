"""Evaluate retrievers on a labelled question set with recall@k and MRR.

Each question in data/questions.jsonl names its source PDF and a short answer phrase.
A chunk counts as relevant if it comes from that PDF and contains the phrase
(compared after lowercasing and stripping punctuation, to tolerate PDF extraction quirks).

Usage:
    python -m paperpal.evaluate                 # results table for BM25 and dense retrieval
    python -m paperpal.evaluate --check         # list questions whose answer phrase is in no chunk
    python -m paperpal.evaluate --details       # rank of the first relevant chunk per question
"""
import argparse
import json
import re
import unicodedata
from pathlib import Path

from paperpal.chunking import load_chunks

K_VALUES = (1, 3, 5, 10)
DEPTH = 10  # how many results to retrieve per question; MRR is computed over this depth (MRR@10)


def normalize_text(text):
    """Expand ligatures, lowercase, and replace every run of non-alphanumeric characters with one space."""
    text = unicodedata.normalize("NFKC", text).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", text).split())


def load_questions(path="data/questions.jsonl"):
    return [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]


def is_relevant(chunk, question):
    return chunk["source"] == question["source"] and normalize_text(question["answer"]) in normalize_text(chunk["text"])


def first_relevant_rank(results, question):
    """1-based rank of the first relevant chunk in `results`, or None if there is none."""
    for rank, (chunk, _) in enumerate(results, start=1):
        if is_relevant(chunk, question):
            return rank
    return None


def recall_at_k(ranks, k):
    """Fraction of questions whose first relevant chunk is within the top k."""
    return sum(r is not None and r <= k for r in ranks) / len(ranks)


def mean_reciprocal_rank(ranks):
    """Average of 1/rank, counting a miss as 0."""
    return sum(1 / r for r in ranks if r is not None) / len(ranks)


def evaluate(retriever, questions, depth=DEPTH):
    ranks = [first_relevant_rank(retriever.search(q["question"], k=depth), q) for q in questions]
    metrics = {f"recall@{k}": recall_at_k(ranks, k) for k in K_VALUES}
    metrics["mrr@10"] = mean_reciprocal_rank(ranks)
    return metrics, ranks


def unanswerable(chunks, questions):
    """Questions whose answer phrase appears in no chunk of the corpus (labels to fix)."""
    return [q for q in questions if not any(is_relevant(c, q) for c in chunks)]


def results_table(rows):
    header = "| Method | " + " | ".join(f"Recall@{k}" for k in K_VALUES) + " | MRR@10 |"
    lines = [header, "|" + "---|" * (len(K_VALUES) + 2)]
    for name, m in rows:
        cells = [f"{m[f'recall@{k}']:.2f}" for k in K_VALUES] + [f"{m['mrr@10']:.2f}"]
        lines.append(f"| {name} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--check", action="store_true", help="only list questions with no relevant chunk")
    parser.add_argument("--details", action="store_true", help="print per-question ranks")
    args = parser.parse_args()

    chunks = load_chunks()
    questions = load_questions(args.questions)

    missing = unanswerable(chunks, questions)
    if missing:
        print(f"{len(missing)} of {len(questions)} questions have no chunk containing their answer phrase:")
        for q in missing:
            print(f"  [{q['source']}] {q['answer']!r}  <- {q['question']}")
    if args.check:
        return
    questions = [q for q in questions if q not in missing]
    print(f"Evaluating on {len(questions)} questions, {len(chunks)} chunks\n")

    from paperpal.bm25 import BM25Retriever
    from paperpal.dense import DenseRetriever
    from paperpal.hybrid import HybridRetriever, RerankRetriever

    bm25, dense = BM25Retriever(chunks), DenseRetriever(chunks)
    hybrid = HybridRetriever(chunks, [bm25, dense])
    retrievers = [
        ("BM25", bm25),
        ("Dense (all-MiniLM-L6-v2)", dense),
        ("Hybrid (RRF)", hybrid),
        ("Hybrid + re-ranker", RerankRetriever(hybrid)),
    ]
    rows, all_ranks = [], {}
    for name, retriever in retrievers:
        metrics, ranks = evaluate(retriever, questions)
        rows.append((name, metrics))
        all_ranks[name] = ranks

    print(results_table(rows))

    if args.details:
        names = [n for n, _ in retrievers]
        print("\n" + " | ".join(["rank: " + n for n in names]) + " | question")
        for i, q in enumerate(questions):
            cells = [str(all_ranks[n][i] or "-") for n in names]
            print(" | ".join(cells) + " | " + q["question"])


if __name__ == "__main__":
    main()
