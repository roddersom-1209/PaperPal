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
