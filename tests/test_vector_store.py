
import pytest

from src.vector_store.store import FAISSVectorStore


@pytest.fixture
def sample_data():
    chunks = [
        {
            "text": "Python is a programming language.",
            "metadata": {"source": "python.txt"}
        },
        {
            "text": "Machine learning uses algorithms.",
            "metadata": {"source": "ml.txt"}
        },
        {
            "text": "Deep learning uses neural networks.",
            "metadata": {"source": "dl.txt"}
        }
    ]

    embeddings = [
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 1.0]
    ]

    return chunks, embeddings


def test_initialization():
    store = FAISSVectorStore(dimension=3)

    assert store.dimension == 3
    assert store.index.ntotal == 0


def test_invalid_dimension():
    with pytest.raises(ValueError):
        FAISSVectorStore(dimension=0)


def test_add_documents(sample_data):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)

    assert store.index.ntotal == 3
    assert len(store.documents) == 3


def test_search_returns_relevant_document(sample_data):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)

    results = store.search([0.9, 0.1, 0.0], top_k=1)

    assert len(results) == 1
    assert results[0]["text"] == chunks[0]["text"]
    assert results[0]["score"] > 0.9


def test_search_top_k(sample_data):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)

    results = store.search([1.0, 0.0, 0.0], top_k=2)

    assert len(results) == 2


def test_search_empty_store():
    store = FAISSVectorStore(dimension=3)

    assert store.search([1.0, 0.0, 0.0]) == []


def test_mismatched_chunk_and_embedding_count():
    store = FAISSVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add(
            [{"text": "Test", "metadata": {}}],
            []
        )


def test_invalid_embedding_dimension(sample_data):
    chunks, _ = sample_data
    store = FAISSVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.add(chunks, [[1.0, 0.0]] * 3)


def test_invalid_query_dimension():
    store = FAISSVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.search([1.0, 0.0])


def test_invalid_top_k():
    store = FAISSVectorStore(dimension=3)

    with pytest.raises(ValueError):
        store.search([1.0, 0.0, 0.0], top_k=0)


def test_save_and_load(sample_data, tmp_path):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)
    store.save(tmp_path, "test-model")

    loaded_store = FAISSVectorStore.load(tmp_path, "test-model")

    assert loaded_store.index.ntotal == 3
    assert len(loaded_store.documents) == 3

    results = loaded_store.search([1.0, 0.0, 0.0], top_k=1)

    assert results[0]["text"] == chunks[0]["text"]


def test_load_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        FAISSVectorStore.load(tmp_path, "test-model")


def test_load_rejects_embedding_model_mismatch(sample_data, tmp_path):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)
    store.save(tmp_path, "model-a")

    with pytest.raises(ValueError, match="Embedding model mismatch"):
        FAISSVectorStore.load(tmp_path, "model-b")


def test_load_rejects_missing_model_metadata(sample_data, tmp_path):
    chunks, embeddings = sample_data
    store = FAISSVectorStore(dimension=3)

    store.add(chunks, embeddings)
    store.save(tmp_path, "test-model")

    (tmp_path / "metadata.json").unlink()

    with pytest.raises(FileNotFoundError, match="Embedding model metadata"):
        FAISSVectorStore.load(tmp_path, "test-model")
