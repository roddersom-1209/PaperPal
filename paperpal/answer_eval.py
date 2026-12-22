"""Evaluate end-to-end answers: closed-book LLM vs RAG with each retriever.

For every question the LLM's answer is checked against the question's `accept` list:
it counts as correct if any accepted phrase appears as whole words in the answer
(after the same normalization used for retrieval evaluation). For RAG answers we also
check whether at least one cited passage [n] is a relevant chunk.

This is a simple, strict string check: a correct answer phrased differently can be
marked wrong, so treat the numbers as a lower bound and use --details to inspect.

Usage:
    python -m paperpal.answer_eval                 # all questions, all methods (slow on CPU)
    python -m paperpal.answer_eval --limit 5       # quick run on the first 5 questions
    python -m paperpal.answer_eval --details       # print every answer
"""
import argparse
import re
import time

from paperpal.chunking import load_chunks
from paperpal.evaluate import is_relevant, load_questions, normalize_text
from paperpal.generate import DEFAULT_MODEL, answer, make_retriever

NOT_FOUND = "not found in the provided papers"


def is_correct(answer_text, question):
    padded = f" {normalize_text(answer_text)} "
    return any(f" {normalize_text(a)} " in padded for a in question["accept"])


def cited_indices(answer_text):
    """Passage numbers cited as [n] (also handles [1, 2])."""
    return {int(n) for group in re.findall(r"\[([\d,\s]+)\]", answer_text) for n in re.findall(r"\d+", group)}


def cites_relevant_chunk(answer_text, chunks, question):
    return any(1 <= i <= len(chunks) and is_relevant(chunks[i - 1], question) for i in cited_indices(answer_text))


def run_method(name, retriever, questions, k, model, details):
    correct = not_found = good_citation = 0
    start = time.perf_counter()
    for q in questions:
        text, chunks = answer(q["question"], retriever, k=k, model=model)
        ok = is_correct(text, q)
        correct += ok
        not_found += NOT_FOUND in normalize_text(text)
        good_citation += bool(chunks) and cites_relevant_chunk(text, chunks, q)
        if details:
            print(f"[{name}] {'OK ' if ok else 'XX '} {q['question']}\n      -> {text[:200]}")
    n = len(questions)
    return {
        "method": name,
        "accuracy": correct / n,
        "not_found": not_found / n,
        "cites_relevant": good_citation / n if retriever else None,
        "seconds_per_question": (time.perf_counter() - start) / n,
    }


def results_table(rows):
    lines = [
        "| Method | Answer accuracy | Said 'not found' | Cited a relevant chunk | Seconds / question |",
        "|---|---|---|---|---|",
    ]
    for r in rows:
        cites = "-" if r["cites_relevant"] is None else f"{r['cites_relevant']:.2f}"
        lines.append(
            f"| {r['method']} | {r['accuracy']:.2f} | {r['not_found']:.2f} | {cites} | {r['seconds_per_question']:.1f} |"
        )
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--questions", default="data/questions.jsonl")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--limit", type=int, help="only use the first N questions")
    parser.add_argument("--details", action="store_true", help="print every answer")
    args = parser.parse_args()

    chunks = load_chunks()
    questions = load_questions(args.questions)[: args.limit]
    methods = [
        ("Closed-book (no retrieval)", None),
        ("RAG + BM25", make_retriever("bm25", chunks)),
        ("RAG + Hybrid + re-ranker", make_retriever("rerank", chunks)),
    ]
    rows = [run_method(name, r, questions, args.k, args.model, args.details) for name, r in methods]
    print(f"\n{len(questions)} questions, model {args.model}, k = {args.k}\n")
    print(results_table(rows))


if __name__ == "__main__":
    main()
