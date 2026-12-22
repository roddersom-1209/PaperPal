# PaperPal

Question answering over a collection of research papers using retrieval-augmented generation (RAG).
Answers cite the paper and page they came from.

## How it works

1. **Chunking**: PDFs are split into overlapping ~250-word chunks, each tagged with its source file and page. Chunks that are mostly repeated text or non-words (extracted figures, tables) are dropped.
2. **Retrieval**: chunks are ranked for a question by
   - **dense retrieval**: cosine similarity of sentence embeddings, computed as one matrix-vector product;
   - **BM25**: a term-weighting model that rewards rare shared words, with term-frequency saturation and length normalization;
   - **hybrid**: both rankings fused with reciprocal rank fusion, optionally re-ordered by a cross-encoder re-ranker.
3. **Generation**: the top-k chunks are numbered and passed to a local LLM (Ollama), which answers only from them and cites them as [1], [2]. A closed-book mode answers without context for comparison.
4. **Evaluation**: recall@k and MRR@10 on 34 labelled questions (`data/questions.jsonl`). A chunk is relevant if it comes from the right paper and contains the answer phrase.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# Optional, no NVIDIA GPU: install the CPU-only PyTorch build first (~200 MB instead of several GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

Install [Ollama](https://ollama.com) and pull the model used for answers:

```bash
ollama pull qwen3.5:9b
```

Put PDF papers in a `papers/` folder. The evaluation set uses these five:

```bash
mkdir -p papers
wget -O papers/attention.pdf https://arxiv.org/pdf/1706.03762
wget -O papers/bert.pdf      https://arxiv.org/pdf/1810.04805
wget -O papers/sbert.pdf     https://arxiv.org/pdf/1908.10084
wget -O papers/dpr.pdf       https://arxiv.org/pdf/2004.04906
wget -O papers/rag.pdf       https://arxiv.org/pdf/2005.11401
```

## Usage

```bash
python -m paperpal.chunking papers/            # build chunks.json
python -m paperpal.dense "what is multi-head attention?"
python -m paperpal.bm25 "multi-head attention"
python -m paperpal.hybrid "multi-head attention" --rerank
python -m paperpal.generate "How many attention heads does the Transformer use?"
python -m paperpal.generate "How many attention heads does the Transformer use?" --closed-book
python -m paperpal.evaluate --check            # verify every question has a matching chunk
python -m paperpal.evaluate --details          # results table + per-question ranks
python -m paperpal.answer_eval --limit 5       # answer accuracy: closed-book vs RAG
pytest                                         # run tests
```

## Results

Retrieval on 34 labelled questions over 5 papers (Attention, BERT, Sentence-BERT, DPR, RAG), 250-word chunks:

| Method | Recall@1 | Recall@3 | Recall@5 | Recall@10 | MRR@10 |
|---|---|---|---|---|---|
| BM25 | 0.38 | 0.65 | 0.71 | 0.79 | 0.54 |
| Dense (all-MiniLM-L6-v2) | 0.41 | 0.59 | 0.68 | 0.71 | 0.52 |
| Hybrid (RRF) | 0.44 | 0.68 | 0.71 | 0.79 | 0.55 |
| **Hybrid + re-ranker** | **0.50** | **0.74** | **0.74** | **0.79** | **0.62** |

- Hybrid retrieval with cross-encoder re-ranking puts the correct chunk first for 50% of questions, up from 38% for BM25 alone, and raises MRR@10 from 0.54 to 0.62.
- BM25 and dense retrieval fail on different questions; fusing them recovers the best of both.
- Example: for *"How many attention heads does the Transformer use?"*, BM25 alone missed the relevant passage and the LLM answered "12 or 16" from BERT's configuration; with re-ranking the passage is ranked first and the answer is "8", cited to attention.pdf p.5.

End-to-end answers from a local LLM (Qwen 3.5 9B via Ollama, k = 5), scored against short accepted answers for all 34 questions:

| Method | Answer accuracy | Said "not found" | Cited a relevant chunk |
|---|---|---|---|
| Closed-book (no retrieval) | 0.41 | 0.00 | - |
| RAG + BM25 | 0.82 | 0.06 | 0.71 |
| **RAG + Hybrid + re-ranker** | **0.88** | **0.03** | **0.74** |

- Retrieval more than doubles answer accuracy (41% to 88%), even though these papers are well known and partly memorized by the model.
- Accuracy (0.88) is higher than the rate of citing a relevant chunk (0.74), so some correct answers still come from the model's memory or cite the wrong passage; scoring is a strict string match, so accuracy is a lower bound.

Bugs found through evaluation: PDF ligatures (e.g. "ﬁ") broke matching of words like "classification" until text was NFKC-normalized, and extracted figure text produced junk chunks that are now filtered.

## Project structure

```
paperpal/
  chunking.py   PDF loading and overlapping chunking
  dense.py      embedding-based retrieval
  bm25.py       BM25 retrieval
  hybrid.py     rank fusion and cross-encoder re-ranking
  evaluate.py   recall@k / MRR evaluation
  generate.py   LLM answers with citations (Ollama)
  answer_eval.py  answer accuracy, closed-book vs RAG
  utils.py      shared helpers
data/
  questions.jsonl   labelled evaluation questions
tests/          unit tests
```

