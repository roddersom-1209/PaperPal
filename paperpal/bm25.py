"""Sparse retrieval with Okapi BM25.

For each query term t present in a chunk:
    IDF(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
    IDF(t) = ln((N - df + 0.5) / (df + 0.5) + 1)

k1 controls term-frequency saturation; b controls document-length normalization.

Usage:
    python -m paperpal.bm25 "multi-head attention"
"""
import math
import re
import sys
from collections import Counter, defaultdict

import numpy as np

from paperpal.chunking import load_chunks
from paperpal.utils import top_k


def tokenize(text):
    """Lowercase and split into alphanumeric tokens."""
    return re.findall(r"\w+", text.lower())


class BM25Retriever:
    def __init__(self, chunks, k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        docs = [tokenize(c["text"]) for c in chunks]

        self.N = len(docs)
        self.lengths = np.array([len(d) for d in docs])
        self.avg_len = self.lengths.mean()

        # Inverted index: term -> {chunk index: term frequency}
        self.index = defaultdict(dict)
        for i, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                self.index[term][i] = tf

        self.idf = {
            term: math.log((self.N - len(postings) + 0.5) / (len(postings) + 0.5) + 1)
            for term, postings in self.index.items()
        }

    def term_score(self, term, i):
        """BM25 contribution of one term to one chunk."""
        tf = self.index[term][i]
        length_norm = 1 - self.b + self.b * self.lengths[i] / self.avg_len
        return self.idf[term] * tf * (self.k1 + 1) / (tf + self.k1 * length_norm)

    def scores(self, query):
        """BM25 score of every chunk for the query."""
        s = np.zeros(self.N)
        for term in set(tokenize(query)):
            for i in self.index.get(term, {}):  # only chunks containing the term
                s[i] += self.term_score(term, i)
        return s

    def search(self, query, k=5):
        """Return the k best (chunk, score) pairs, best first."""
        s = self.scores(query)
        return [(self.chunks[i], float(s[i])) for i in top_k(s, k)]


if __name__ == "__main__":
    query = sys.argv[1] if len(sys.argv) > 1 else "multi-head attention"
    retriever = BM25Retriever(load_chunks())
    for rank, (c, score) in enumerate(retriever.search(query), start=1):
        print(f"{rank}. {score:.2f}  [{c['source']} p.{c['page']}]  {c['text'][:120]}...")
