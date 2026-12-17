
import pytest

from src.chunking.recursive import RecursiveChunker


def test_empty_text():
    chunker = RecursiveChunker()
    assert chunker.chunk("") == []


def test_basic_chunking():
    chunker = RecursiveChunker(chunk_size=50, overlap=0)

    text = (
        "Artificial intelligence is evolving rapidly. "
        "Machine learning is a major part of AI. "
        "Deep learning uses neural networks."
    )

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 50 for chunk in chunks)


def test_chunk_metadata():
    chunker = RecursiveChunker(chunk_size=50, overlap=0)

    chunks = chunker.chunk(
        "This is a sample document for testing.",
        metadata={"source": "sample.txt"}
    )

    assert chunks[0]["metadata"]["source"] == "sample.txt"
    assert chunks[0]["metadata"]["chunking_strategy"] == "recursive"
    assert chunks[0]["metadata"]["chunk_id"] == 0


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        RecursiveChunker(chunk_size=50, overlap=50)


def test_long_unbroken_text():
    chunker = RecursiveChunker(chunk_size=10, overlap=0)

    chunks = chunker.chunk("A" * 25)

    assert all(len(chunk["text"]) <= 10 for chunk in chunks)


def test_chunk_overlap():
    chunker = RecursiveChunker(chunk_size=10, overlap=3)

    chunks = chunker.chunk("ABCDEFGHIJKLMNOPQRSTUVWXYZ")

    assert len(chunks) > 1

    for i in range(1, len(chunks)):
        previous = chunks[i - 1]["text"]
        current = chunks[i]["text"]

        assert previous[-3:] == current[:3]
