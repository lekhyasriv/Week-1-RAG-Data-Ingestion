
import pytest

from src.chunking.registry import (
    get_chunker,
    available_chunkers
)
from src.chunking.fixed_size import FixedSizeChunker
from src.chunking.recursive import RecursiveChunker
from src.chunking.token_based import TokenBasedChunker
from src.chunking.markdown import MarkdownChunker
from src.chunking.semantic import SemanticChunker


def test_available_chunkers():
    assert set(available_chunkers()) == {
        "fixed_size",
        "recursive",
        "token_based",
        "markdown",
        "semantic"
    }


@pytest.mark.parametrize(
    "strategy, expected_class",
    [
        ("fixed_size", FixedSizeChunker),
        ("recursive", RecursiveChunker),
        ("token_based", TokenBasedChunker),
        ("markdown", MarkdownChunker),
        ("semantic", SemanticChunker),
    ]
)
def test_get_chunker(strategy, expected_class):
    chunker = get_chunker(strategy)

    assert isinstance(chunker, expected_class)


def test_strategy_is_case_insensitive():
    chunker = get_chunker("FIXED_SIZE")

    assert isinstance(chunker, FixedSizeChunker)


def test_custom_parameters():
    chunker = get_chunker(
        "fixed_size",
        chunk_size=100,
        overlap=20
    )

    assert chunker.chunk_size == 100
    assert chunker.overlap == 20


def test_invalid_strategy():
    with pytest.raises(ValueError):
        get_chunker("unknown")
