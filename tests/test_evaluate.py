import math

from paperpal.evaluate import (
    first_relevant_rank,
    is_relevant,
    mean_reciprocal_rank,
    normalize_text,
    recall_at_k,
)

Q = {"question": "heads?", "source": "a.pdf", "answer": "h = 8 parallel"}


def chunk(text, source="a.pdf"):
    return {"id": 0, "source": source, "page": 1, "text": text}


def test_normalize_text_ignores_case_and_punctuation():
    assert normalize_text("Total Parameters=110M,") == "total parameters 110m"


def test_relevance_needs_phrase_and_source():
    assert is_relevant(chunk("we employ h = 8 parallel layers"), Q)
    assert not is_relevant(chunk("we employ h = 8 parallel layers", source="b.pdf"), Q)
    assert not is_relevant(chunk("we employ many layers"), Q)


def test_first_relevant_rank():
    results = [(chunk("nothing"), 0.9), (chunk("h=8 parallel heads"), 0.8)]
    assert first_relevant_rank(results, Q) == 2
    assert first_relevant_rank(results[:1], Q) is None

def test_normalize_text_expands_ligatures():
    assert normalize_text("special classi\ufb01cation token") == "special classification token"

def test_metrics_match_hand_example():
    ranks = [1, 3, None, 2]
    assert recall_at_k(ranks, 1) == 0.25
    assert recall_at_k(ranks, 3) == 0.75
    assert math.isclose(mean_reciprocal_rank(ranks), (1 + 1 / 3 + 0 + 1 / 2) / 4)
