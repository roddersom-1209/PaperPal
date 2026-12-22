"""Answer questions with a local LLM (Ollama), grounded in retrieved chunks.

The top-k chunks are numbered and placed in the prompt; the model is told to answer only
from them and to cite them as [1], [2], ... With --closed-book no context is given, which
shows what the model answers from its own training data alone.

Requires a running Ollama server (https://ollama.com) with the model pulled:
    ollama pull qwen3.5:9b

Usage:
    python -m paperpal.generate "How many attention heads does the Transformer use?"
    python -m paperpal.generate "..." --retriever dense --k 3
    python -m paperpal.generate "..." --closed-book
"""
import argparse
import json
import urllib.request

from paperpal.chunking import load_chunks

OLLAMA_URL = "http://localhost:11434/api/chat"
DEFAULT_MODEL = "qwen3.5:9b"
CONTEXT_TOKENS = 8192  # Ollama's default can be 4096, which silently truncates long prompts
TEMPERATURE = 0.1      # low temperature: stick to the most likely tokens

SYSTEM_RAG = (
    "You answer questions about research papers using ONLY the numbered context passages. "
    "Cite the passages you use like [1] or [2][3]. "
    "If the answer is not in the context, reply exactly: Not found in the provided papers."
)
SYSTEM_CLOSED_BOOK = "You answer questions about research papers. Be concise."


def build_prompt(question, chunks):
    """Number the chunks [1]..[k] with their source and page, then append the question."""
    context = "\n\n".join(
        f"[{i}] ({c['source']}, p.{c['page']})\n{c['text']}" for i, c in enumerate(chunks, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"


def chat(system, prompt, model=DEFAULT_MODEL):
    """Send one request to the Ollama chat API and return the reply text."""
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}],
        "stream": False,
        "think": False,  # skip the reasoning trace; the answer is in the context
        "options": {"temperature": TEMPERATURE, "num_ctx": CONTEXT_TOKENS},
    }
    request = urllib.request.Request(
        OLLAMA_URL, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(request, timeout=600) as response:
        return json.loads(response.read())["message"]["content"].strip()


def answer(question, retriever=None, k=5, model=DEFAULT_MODEL):
    """Return (answer_text, chunks_used). With no retriever, answer closed-book."""
    if retriever is None:
        return chat(SYSTEM_CLOSED_BOOK, f"Question: {question}\nAnswer:", model), []
    chunks = [c for c, _ in retriever.search(question, k=k)]
    return chat(SYSTEM_RAG, build_prompt(question, chunks), model), chunks


def make_retriever(name, chunks):
    if name == "bm25":
        from paperpal.bm25 import BM25Retriever
        return BM25Retriever(chunks)
    if name in ("hybrid", "rerank"):
        from paperpal.hybrid import build_hybrid
        return build_hybrid(chunks, rerank=(name == "rerank"))
    from paperpal.dense import DenseRetriever
    return DenseRetriever(chunks)



def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--retriever", choices=["bm25", "dense", "hybrid", "rerank"], default="bm25")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--closed-book", action="store_true", help="answer without any retrieved context")
    args = parser.parse_args()

    retriever = None if args.closed_book else make_retriever(args.retriever, load_chunks())
    text, used = answer(args.question, retriever, k=args.k, model=args.model)

    print(text)
    if used:
        print("\nSources:")
        for i, c in enumerate(used, start=1):
            print(f"  [{i}] {c['source']} p.{c['page']}")


if __name__ == "__main__":
    main()
