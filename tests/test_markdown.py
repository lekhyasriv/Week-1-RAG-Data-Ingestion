
import pytest

from src.chunking.markdown import MarkdownChunker


def test_empty_text():
    chunker = MarkdownChunker()
    assert chunker.chunk("") == []


def test_heading_metadata():
    chunker = MarkdownChunker(chunk_size=100, overlap=10)

    text = """# Introduction

This is the introduction.

## Methods

This section describes the methods."""

    chunks = chunker.chunk(text)

    assert len(chunks) == 2
    assert chunks[0]["metadata"]["heading"] == "Introduction"
    assert chunks[0]["metadata"]["heading_level"] == 1
    assert chunks[1]["metadata"]["heading"] == "Methods"
    assert chunks[1]["metadata"]["heading_level"] == 2


def test_multiple_headings():
    chunker = MarkdownChunker(chunk_size=100, overlap=10)

    text = """# First

Content one.

# Second

Content two.

# Third

Content three."""

    chunks = chunker.chunk(text)

    headings = [chunk["metadata"]["heading"] for chunk in chunks]

    assert headings == ["First", "Second", "Third"]


def test_long_section_is_split():
    chunker = MarkdownChunker(chunk_size=20, overlap=5)

    text = "# Introduction\n\n" + ("This is a long sentence. " * 8)

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 20 for chunk in chunks)


def test_chunk_overlap():
    chunker = MarkdownChunker(chunk_size=20, overlap=5)

    text = "# Introduction\n\n" + ("abcdefghij " * 6)

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert chunks[0]["text"][-5:] == chunks[1]["text"][:5]


def test_heading_inside_code_block_is_not_a_section():
    chunker = MarkdownChunker(chunk_size=100, overlap=10)

    text = """# Real Heading

Some content.

```markdown
# Fake Heading
This is code.
```"""

    chunks = chunker.chunk(text)

    headings = [chunk["metadata"]["heading"] for chunk in chunks]

    assert headings == ["Real Heading"]


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        MarkdownChunker(chunk_size=10, overlap=10)
