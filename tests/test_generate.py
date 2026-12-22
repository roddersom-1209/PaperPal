from paperpal.generate import build_prompt


def test_build_prompt_numbers_chunks_with_sources():
    chunks = [
        {"source": "attention.pdf", "page": 5, "text": "h = 8 heads"},
        {"source": "bert.pdf", "page": 3, "text": "110M parameters"},
    ]
    prompt = build_prompt("How many heads?", chunks)
    assert "[1] (attention.pdf, p.5)\nh = 8 heads" in prompt
    assert "[2] (bert.pdf, p.3)\n110M parameters" in prompt
    assert prompt.endswith("Question: How many heads?\nAnswer:")
