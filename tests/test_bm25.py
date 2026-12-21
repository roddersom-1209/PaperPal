import math

import numpy as np

from paperpal.bm25 import BM25Retriever, tokenize


def make_chunks(texts):
    return [{"id": i, "source": "test", "page": 1, "text": t} for i, t in enumerate(texts)]


def test_tokenize():
    assert tokenize("Error E1027, GPT-4!") == ["error", "e1027", "gpt", "4"]


def test_term_frequency_saturates():
    # With b = 0 (no length effect) and IDF factored out, repeats give diminishing returns.
    k1 = 1.5
    sat = lambda tf: tf * (k1 + 1) / (tf + k1)
    assert [round(sat(t), 2) for t in (1, 2, 10)] == [1.0, 1.43, 2.17]


def test_long_chunks_are_discounted():
    k1, b = 1.5, 0.75
    single_match = lambda ratio: (k1 + 1) / (1 + k1 * (1 - b + b * ratio))
    assert [round(single_match(r), 2) for r in (2, 1, 0.5)] == [0.69, 1.0, 1.29]


def test_rare_term_ranks_first():
    r = BM25Retriever(make_chunks(["cat sat on mat", "dog sat on log", "cat chased dog"]))
    ranked = [c["text"] for c, _ in r.search("cat mat", k=3)]
    assert ranked == ["cat sat on mat", "cat chased dog", "dog sat on log"]


def test_unknown_terms_score_zero():
    r = BM25Retriever(make_chunks(["a b c", "d e f"]))
    assert np.all(r.scores("zzz") == 0)


def test_idf_formula():
    r = BM25Retriever(make_chunks(["cat sat", "dog sat", "cat dog"]))
    assert math.isclose(r.idf["cat"], math.log((3 - 2 + 0.5) / (2 + 0.5) + 1))
