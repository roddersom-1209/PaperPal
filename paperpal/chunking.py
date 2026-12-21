"""Load PDFs and split them into overlapping word chunks.

Each chunk keeps the file name and the page it starts on, so answers can cite their source.

Usage:
    python -m paperpal.chunking papers/        # writes chunks.json
"""
import json
import re
import sys
from pathlib import Path

from pypdf import PdfReader

CHUNK_WORDS = 250    # words per chunk
OVERLAP_WORDS = 50   # words shared with the previous chunk, so passages are not cut at boundaries


def read_pdf_words(path):
    """Return every word in a PDF as (word, page_number) pairs."""
    words = []
    for page_no, page in enumerate(PdfReader(path).pages, start=1):
        text = page.extract_text() or ""
        text = re.sub(r"-\n(\w)", r"\1", text)  # re-join words hyphenated across line breaks
        words.extend((w, page_no) for w in text.split())
    return words


def chunk_words(words, size=CHUNK_WORDS, overlap=OVERLAP_WORDS):
    """Split (word, page) pairs into windows of `size` words, each starting `size - overlap` after the last."""
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    step = size - overlap
    chunks = []
    for start in range(0, len(words), step):
        window = words[start:start + size]
        chunks.append({"page": window[0][1], "text": " ".join(w for w, _ in window)})
        if start + size >= len(words):
            break
    return chunks


def build_chunks(folder):
    """Chunk every PDF in `folder` and give each chunk an id and source file name."""
    chunks = []
    for pdf in sorted(Path(folder).glob("*.pdf")):
        for c in chunk_words(read_pdf_words(pdf)):
            chunks.append({"id": len(chunks), "source": pdf.name, **c})
    return chunks


def load_chunks(path="chunks.json"):
    return json.loads(Path(path).read_text())


if __name__ == "__main__":
    folder = sys.argv[1] if len(sys.argv) > 1 else "papers"
    chunks = build_chunks(folder)
    Path("chunks.json").write_text(json.dumps(chunks, indent=1))
    print(f"Saved {len(chunks)} chunks from {folder} to chunks.json")
