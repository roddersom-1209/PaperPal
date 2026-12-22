import math

from paperpal.hybrid import HybridRetriever, reciprocal_rank_fusion


def test_rrf_rewards_agreement():
    # chunk "C" is 3rd and 2nd; "A" is 1st in one list and 5th in the other.
    bm25 = ["A", "x1", "C", "x2", "x3"]
    dense = ["y1", "C", "y2", "y3", "A"]
    s = reciprocal_rank_fusion([bm25, dense])
    assert math.isclose(s["C"], 1 / 63 + 1 / 62)
    assert math.isclose(s["A"], 1 / 61 + 1 / 65)
    assert s["C"] > s["A"]


def test_missing_chunk_adds_nothing():
    s = reciprocal_rank_fusion([["A"], ["B"]])
    assert math.isclose(s["A"], 1 / 61) and math.isclose(s["B"], 1 / 61)


class FakeRetriever:
    def __init__(self, chunks, order):
        self.chunks, self.order = chunks, order

    def search(self, query, k=5):
        return [(self.chunks[i], 1.0) for i in self.order[:k]]


def test_hybrid_search_combines_rankings():
    chunks = [{"id": i, "source": "a.pdf", "page": 1, "text": str(i)} for i in range(4)]
    hybrid = HybridRetriever(chunks, [FakeRetriever(chunks, [0, 2, 1]), FakeRetriever(chunks, [3, 2, 1])])
    assert [c["id"] for c, _ in hybrid.search("q", k=2)] == [2, 1]
