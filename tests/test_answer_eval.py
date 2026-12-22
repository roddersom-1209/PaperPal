from paperpal.answer_eval import cited_indices, cites_relevant_chunk, is_correct

Q = {"question": "How many heads?", "source": "a.pdf", "answer": "h = 8 parallel", "accept": ["8", "eight"]}


def test_is_correct_matches_whole_words_only():
    assert is_correct("The Transformer uses 8 heads [1].", Q)
    assert is_correct("It uses eight attention heads.", Q)
    assert not is_correct("Published in 2018 with 28 layers.", Q)


def test_cited_indices():
    assert cited_indices("Eight heads [1][3], see also [2, 4].") == {1, 2, 3, 4}
    assert cited_indices("No citations here.") == set()


def test_cites_relevant_chunk():
    chunks = [
        {"source": "a.pdf", "page": 1, "text": "unrelated"},
        {"source": "a.pdf", "page": 5, "text": "we use h = 8 parallel heads"},
    ]
    assert cites_relevant_chunk("Eight [2].", chunks, Q)
    assert not cites_relevant_chunk("Eight [1].", chunks, Q)
    assert not cites_relevant_chunk("Eight [7].", chunks, Q)
