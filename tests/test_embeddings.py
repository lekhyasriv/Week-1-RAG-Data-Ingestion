
import pytest

from src.embeddings.embedder import TextEmbedder


class FakeModel:

    def encode(
        self,
        texts,
        batch_size,
        normalize_embeddings,
        convert_to_numpy,
        show_progress_bar
    ):
        return [
            [1.0, 0.0, 0.5]
            for _ in texts
        ]


def test_embed_single_text():
    embedder = TextEmbedder(model=FakeModel())

    result = embedder.embed(["Hello world"])

    assert len(result) == 1
    assert result[0] == [1.0, 0.0, 0.5]


def test_embed_multiple_texts():
    embedder = TextEmbedder(model=FakeModel())

    result = embedder.embed([
        "First sentence.",
        "Second sentence."
    ])

    assert len(result) == 2
    assert all(len(vector) == 3 for vector in result)


def test_empty_input():
    embedder = TextEmbedder(model=FakeModel())

    assert embedder.embed([]) == []


def test_empty_string_rejected():
    embedder = TextEmbedder(model=FakeModel())

    with pytest.raises(ValueError):
        embedder.embed([""])


def test_non_string_input_rejected():
    embedder = TextEmbedder(model=FakeModel())

    with pytest.raises(TypeError):
        embedder.embed(["Hello", 123])


def test_invalid_batch_size():
    with pytest.raises(ValueError):
        TextEmbedder(batch_size=0)


def test_model_is_loaded_lazily():
    embedder = TextEmbedder(model=FakeModel())

    assert embedder._model is not None


def test_embedding_dimension():
    embedder = TextEmbedder(model=FakeModel())

    result = embedder.embed(["Test"])

    assert len(result[0]) == 3
