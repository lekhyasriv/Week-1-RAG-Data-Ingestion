
import pytest

from src.chunking.semantic import SemanticChunker


def fake_embeddings(sentences):
    vectors = {
        "Cats are wonderful pets.": [1.0, 0.0],
        "Cats enjoy playing.": [0.9, 0.1],
        "Python is a programming language.": [0.0, 1.0],
        "Python is widely used in AI.": [0.1, 0.9],
    }
    return [vectors[sentence] for sentence in sentences]


def test_empty_text():
    chunker = SemanticChunker(
        embedding_function=fake_embeddings
    )
    assert chunker.chunk("") == []
    assert chunker.chunk("   ") == []


def test_semantic_grouping():
    chunker = SemanticChunker(
        chunk_size=200,
        overlap=0,
        similarity_threshold=0.5,
        embedding_function=fake_embeddings
    )

    text = (
        "Cats are wonderful pets. "
        "Cats enjoy playing. "
        "Python is a programming language. "
        "Python is widely used in AI."
    )

    chunks = chunker.chunk(text)

    assert len(chunks) == 2
    assert chunks[0]["metadata"]["semantic_group"] == 0
    assert chunks[1]["metadata"]["semantic_group"] == 1


def test_chunk_metadata():
    chunker = SemanticChunker(
        embedding_function=fake_embeddings
    )

    text = "Cats are wonderful pets. Cats enjoy playing."

    chunks = chunker.chunk(text, {"source": "test.txt"})

    assert chunks[0]["metadata"]["source"] == "test.txt"
    assert chunks[0]["metadata"]["chunk_id"] == 0
    assert chunks[0]["metadata"]["chunking_strategy"] == "semantic"


def test_cosine_similarity():
    similarity = SemanticChunker._cosine_similarity(
        [1, 0],
        [1, 0]
    )

    assert similarity == pytest.approx(1.0)


def test_zero_vector_similarity():
    similarity = SemanticChunker._cosine_similarity(
        [0, 0],
        [1, 0]
    )

    assert similarity == 0.0


def test_different_embedding_dimensions():
    with pytest.raises(ValueError):
        SemanticChunker._cosine_similarity(
            [1, 0],
            [1, 0, 1]
        )


def test_invalid_chunk_size():
    with pytest.raises(ValueError):
        SemanticChunker(chunk_size=0)


def test_invalid_overlap():
    with pytest.raises(ValueError):
        SemanticChunker(chunk_size=10, overlap=10)


def test_invalid_similarity_threshold():
    with pytest.raises(ValueError):
        SemanticChunker(similarity_threshold=1.5)


def test_embedding_count_mismatch():
    chunker = SemanticChunker(
        embedding_function=lambda sentences: [[1, 0]]
    )

    text = "First sentence. Second sentence."

    with pytest.raises(ValueError):
        chunker.chunk(text)


def test_long_sentence_is_split():
    chunker = SemanticChunker(
        chunk_size=20,
        overlap=0,
        embedding_function=lambda sentences: [[1, 0] for _ in sentences]
    )

    text = "A" * 45 + "."

    chunks = chunker.chunk(text)

    assert len(chunks) > 1
    assert all(len(chunk["text"]) <= 20 for chunk in chunks)
