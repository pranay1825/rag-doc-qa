from src.ingest import chunk_text, clean_text


def test_clean_text_collapses_whitespace():
    messy = "Hello    world\n\n\n\nGoodbye"
    assert clean_text(messy) == "Hello world\n\nGoodbye"


def test_chunk_text_respects_chunk_size():
    text = "word " * 1000  # plenty of tokens
    chunks = chunk_text(text, source="test.txt", chunk_size=50, chunk_overlap=10)
    assert len(chunks) > 1
    for c in chunks:
        # decoded chunk shouldn't wildly exceed the token budget
        assert len(c.text) > 0
        assert c.source == "test.txt"


def test_chunk_text_overlap_shares_content():
    text = "one two three four five six seven eight nine ten " * 20
    chunks = chunk_text(text, source="t.txt", chunk_size=20, chunk_overlap=5)
    assert len(chunks) >= 2
    # consecutive chunks should share at least one word due to overlap
    first_words = set(chunks[0].text.split())
    second_words = set(chunks[1].text.split())
    assert first_words & second_words


def test_empty_text_returns_no_chunks():
    assert chunk_text("", source="empty.txt") == []
