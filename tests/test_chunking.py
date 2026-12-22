import pytest
 
from paperpal.chunking import chunk_words
 
 
def words(n, page=1):
    return [(f"w{i}", page) for i in range(n)]
 
 
def test_chunks_overlap():
    chunks = chunk_words(words(450), size=250, overlap=50)
    assert len(chunks) == 2
    first, second = chunks[0]["text"].split(), chunks[1]["text"].split()
    assert first[-50:] == second[:50]
 
 
def test_short_document_is_one_chunk():
    assert len(chunk_words(words(10), size=250, overlap=50)) == 1
 
 
def test_chunk_records_start_page():
    ws = words(200, page=1) + words(200, page=2)
    chunks = chunk_words(ws, size=250, overlap=50)
    assert [c["page"] for c in chunks] == [1, 2]
 
 
def test_overlap_must_be_smaller_than_size():
    with pytest.raises(ValueError):
        chunk_words(words(10), size=50, overlap=50)
 
 
def test_low_quality_detects_repeated_text():
    from paperpal.chunking import is_low_quality
 
    assert is_low_quality("the law will never be perfect " * 40)
    assert is_low_quality("1 2 3 4 5 6 7 8 = + - 0.5 0.7 x")
    assert not is_low_quality(
        "BERT is pre-trained with two unsupervised tasks: a masked language model "
        "that predicts randomly hidden tokens and next sentence prediction"
    )



def test_low_quality_detects_partly_repeated_text():
    from paperpal.chunking import is_low_quality

    caption = "Figure 4: Two attention heads in layer 5 of 6 involved in anaphora resolution."
    sentence = "The Law will never be perfect , but its application should be just . <EOS> <pad>"
    assert is_low_quality(" ".join([caption, sentence, sentence, caption, sentence, sentence]))
 