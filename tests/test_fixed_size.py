
import pytest

from src.chunking.fixed_size import FixedSizeChunker


def test_basic_chunking():
    chunker = FixedSizeChunker(chunk_size=5, overlap=2)

    chunks = chunker.chunk("ABCDEFGHIJKLMNO")

    assert [chunk["text"] for chunk in chunks] == [
        "ABCDE",
        "DEFGH",
        "GHIJK",
        "JKLMN",
        "MNO"
    ]


def test_chunk_metadata():
    chunker = FixedSizeChunker(chunk_size=5, overlap=2)

    chunks = chunker.chunk(
        "ABCDEFGHIJ",
        metadata={"source": "sample.txt"}
    )

    assert chunks[0]["metadata"]["source"] == "sample.txt"
    assert chunks[0]["metadata"]["chunking_strategy"] == "fixed_size"
    assert chunks[0]["metadata"]["chunk_id"] == 0


def test_empty_text():
    chunker = FixedSizeChunker()

    assert chunker.chunk("") == []


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        FixedSizeChunker(chunk_size=5, overlap=5)


def test_no_overlap():
    chunker = FixedSizeChunker(chunk_size=5, overlap=0)

    chunks = chunker.chunk("ABCDEFGHIJ")

    assert [chunk["text"] for chunk in chunks] == [
        "ABCDE",
        "FGHIJ"
    ]
