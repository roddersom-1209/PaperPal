# PaperPal

Question answering over a collection of research papers using retrieval-augmented generation (RAG).
Answers cite the paper and page they came from.

> Work in progress.

## How it works

1. **Chunking**: PDFs are split into overlapping ~250-word chunks, each tagged with its source file and page.
2. **Retrieval**: chunks are ranked for a question by
   - **dense retrieval**: cosine similarity of sentence embeddings, computed as one matrix-vector product;
   - **BM25**: a term-weighting model that rewards rare shared words, with term-frequency saturation and length normalization.
3. **Generation** *(in progress)*: the top-k chunks are passed to an LLM, which answers with citations.
4. **Evaluation** *(in progress)*: recall@k and MRR on a labelled question set.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Put PDF papers in a `papers/` folder.

## Usage

```bash
python -m paperpal.chunking papers/            # build chunks.json
python -m paperpal.dense "what is multi-head attention?"
python -m paperpal.bm25 "multi-head attention"
pytest                                         # run tests
```

## Project structure

```
paperpal/
  chunking.py   PDF loading and overlapping chunking
  dense.py      embedding-based retrieval
  bm25.py       BM25 retrieval
  utils.py      shared helpers
tests/          unit tests
```
