"""Hybrid retrieval with reciprocal rank fusion, plus optional cross-encoder re-ranking.

BM25 scores (e.g. 10.8) and cosine scores (e.g. 0.57) are on different scales, so they are
combined by rank instead of by score. Reciprocal rank fusion (RRF) gives each chunk

    score = sum over retrievers of 1 / (c + rank)        (c = 60; a missing chunk adds 0)

so a chunk ranked well by both retrievers beats one ranked first by only one of them.

The re-ranker is a cross-encoder: it reads the question and a chunk together and outputs a
relevance score. It is more accurate than comparing two separate embeddings but much slower,
so it only re-orders the top candidates from the hybrid retriever.

Usage:
    python -m paperpal.hybrid "How many attention heads does the Transformer use?"
    python -m paperpal.hybrid "..." --rerank
"""
import argparse
from collections import defaultdict

import numpy as np

from paperpal.chunking import load_chunks
from paperpal.utils import top_k

RRF_C = 60                # damping constant from the original RRF paper (Cormack et al., 2009)
CANDIDATES = 30           # how many results each retriever contributes to the fusion / re-ranker
RERANK_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def reciprocal_rank_fusion(rankings, c=RRF_C):
    """Fuse ranked lists of chunk ids into one {chunk_id: score} dict."""
    scores = defaultdict(float)
    for ranking in rankings:
        for rank, chunk_id in enumerate(ranking, start=1):
            scores[chunk_id] += 1 / (c + rank)
    return dict(scores)


class HybridRetriever:
    def __init__(self, chunks, retrievers, candidates=CANDIDATES):
        self.chunks, self.retrievers, self.candidates = chunks, retrievers, candidates

    def search(self, query, k=5):
        rankings = [[c["id"] for c, _ in r.search(query, k=self.candidates)] for r in self.retrievers]
        fused = reciprocal_rank_fusion(rankings)
        ids = sorted(fused, key=fused.get, reverse=True)[:k]
        return [(self.chunks[i], fused[i]) for i in ids]


class RerankRetriever:
    def __init__(self, base, model_name=RERANK_MODEL, candidates=CANDIDATES):
        from sentence_transformers import CrossEncoder

        self.base, self.candidates = base, candidates
        self.model = CrossEncoder(model_name)

    def search(self, query, k=5):
        candidates = [c for c, _ in self.base.search(query, k=self.candidates)]
        scores = np.asarray(self.model.predict([(query, c["text"]) for c in candidates]))
        return [(candidates[i], float(scores[i])) for i in top_k(scores, k)]


def build_hybrid(chunks, rerank=False):
    from paperpal.bm25 import BM25Retriever
    from paperpal.dense import DenseRetriever

    hybrid = HybridRetriever(chunks, [BM25Retriever(chunks), DenseRetriever(chunks)])
    return RerankRetriever(hybrid) if rerank else hybrid


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("question")
    parser.add_argument("--rerank", action="store_true")
    args = parser.parse_args()

    retriever = build_hybrid(load_chunks(), rerank=args.rerank)
    for rank, (c, score) in enumerate(retriever.search(args.question), start=1):
        print(f"{rank}. {score:.4f}  [{c['source']} p.{c['page']}]  {c['text'][:120]}...")
