# PaperPal

Question answering over a collection of research papers using retrieval-augmented generation (RAG).
Answers cite the paper and page they came from.

> Work in progress.

## How it works

1. **Chunking**: PDFs are split into overlapping ~250-word chunks, each tagged with its source file and page. Chunks that are mostly repeated text or non-words (extracted figures, tables) are dropped.
2. **Retrieval**: chunks are ranked for a question by
   - **dense retrieval**: cosine similarity of sentence embeddings, computed as one matrix-vector product;
   - **BM25**: a term-weighting model that rewards rare shared words, with term-frequency saturation and length normalization.
3. **Generation** *(in progress)*: the top-k chunks are passed to an LLM, which answers with citations.
4. **Evaluation**: recall@k and MRR@10 on 34 labelled questions (`data/questions.jsonl`). A chunk is relevant if it comes from the right paper and contains the answer phrase.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
# Optional, no NVIDIA GPU: install the CPU-only PyTorch build first (~200 MB instead of several GB)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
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
python -m paperpal.evaluate --check            # verify every question has a matching chunk
python -m paperpal.evaluate --details          # results table + per-question ranks
pytest                                         # run tests
```

## Results

*(to be filled in after running the evaluation)*

## Project structure

```
paperpal/
  chunking.py   PDF loading and overlapping chunking
  dense.py      embedding-based retrieval
  bm25.py       BM25 retrieval
  evaluate.py   recall@k / MRR evaluation
  utils.py      shared helpers
data/
  questions.jsonl   labelled evaluation questions
tests/          unit tests
```
