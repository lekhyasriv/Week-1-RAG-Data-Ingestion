
import pytest

from src.chunking.token_based import TokenBasedChunker


def test_empty_text():
    chunker = TokenBasedChunker()
    assert chunker.chunk("") == []


def test_basic_chunking():
    chunker = TokenBasedChunker(chunk_size=10, overlap=0)

    text = "Artificial intelligence and machine learning " * 5
    chunks = chunker.chunk(text)

    assert len(chunks) > 1

    assert all(
        chunk["metadata"]["token_count"] <= 10
        for chunk in chunks
    )


def test_chunk_metadata():
    chunker = TokenBasedChunker(chunk_size=20, overlap=0)

    chunks = chunker.chunk(
        "Testing token based chunking.",
        metadata={"source": "sample.txt"}
    )

    assert chunks[0]["metadata"]["source"] == "sample.txt"
    assert chunks[0]["metadata"]["chunking_strategy"] == "token_based"
    assert chunks[0]["metadata"]["chunk_id"] == 0
    assert "token_count" in chunks[0]["metadata"]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        TokenBasedChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        TokenBasedChunker(chunk_size=10, overlap=10)


def test_token_overlap():
    chunker = TokenBasedChunker(chunk_size=10, overlap=3)

    text = "Artificial intelligence is transforming the modern world. " * 5
    chunks = chunker.chunk(text)

    assert len(chunks) > 1

    for i in range(1, len(chunks)):

        previous = chunks[i - 1]["metadata"]
        current = chunks[i]["metadata"]

        assert previous["token_end"] - current["token_start"] == 3
