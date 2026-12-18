
import pytest

from src.pipeline.ingestion import IngestionPipeline


@pytest.fixture
def mock_pipeline(monkeypatch):

    pipeline = IngestionPipeline.__new__(IngestionPipeline)

    pipeline.strategy = "recursive"
    pipeline.embedding_model = "sentence-transformers/all-MiniLM-L6-v2"
    pipeline.vector_store = None

    class FakeEmbedder:

        def embed(self, texts):
            return [
                [1.0, 0.0, 0.0]
                for _ in texts
            ]

    class FakeChunker:

        def chunk(self, text, metadata=None):
            return [
                {
                    "chunk_id": 0,
                    "text": text[:20],
                    "metadata": {
                        **(metadata or {}),
                        "chunk_id": 0,
                        "chunking_strategy": "recursive"
                    }
                }
            ]

    pipeline.embedder = FakeEmbedder()
    pipeline.chunker = FakeChunker()

    return pipeline


def test_ingest_document(mock_pipeline, monkeypatch):

    from src.pipeline import ingestion

    monkeypatch.setattr(
        ingestion,
        "load_document",
        lambda path: {
            "text": "This is a sample document for testing.",
            "metadata": {
                "file_name": "sample.txt",
                "source": "sample.txt"
            }
        }
    )

    result = mock_pipeline.ingest("sample.txt")

    assert result["file_name"] == "sample.txt"
    assert result["total_chunks"] == 1
    assert result["embedding_dimension"] == 3
    assert result["vector_count"] == 1


def test_ingest_empty_document(mock_pipeline, monkeypatch):

    from src.pipeline import ingestion

    monkeypatch.setattr(
        ingestion,
        "load_document",
        lambda path: {
            "text": "   ",
            "metadata": {"file_name": "empty.txt"}
        }
    )

    with pytest.raises(ValueError, match="no usable text"):
        mock_pipeline.ingest("empty.txt")


def test_search_without_ingestion(mock_pipeline):

    with pytest.raises(RuntimeError, match="No documents"):
        mock_pipeline.search("What is this document about?")


def test_search_after_ingestion(mock_pipeline, monkeypatch):

    from src.pipeline import ingestion

    monkeypatch.setattr(
        ingestion,
        "load_document",
        lambda path: {
            "text": "Artificial intelligence is transforming technology.",
            "metadata": {"file_name": "ai.txt"}
        }
    )

    mock_pipeline.ingest("ai.txt")

    results = mock_pipeline.search("What is artificial intelligence?")

    assert len(results) == 1
    assert results[0]["text"] == "Artificial intellige"
    assert "score" in results[0]


def test_save_without_ingestion(mock_pipeline):

    with pytest.raises(RuntimeError, match="No documents"):
        mock_pipeline.save("data/processed")


def test_load_saved_vector_store(mock_pipeline, tmp_path):

    from src.vector_store.store import FAISSVectorStore

    # Create a real FAISS store with one sample document.
    store = FAISSVectorStore(dimension=3)

    chunks = [
        {
            "chunk_id": 0,
            "text": "Artificial intelligence is transforming technology.",
            "metadata": {
                "file_name": "ai.txt",
                "chunking_strategy": "recursive"
            }
        }
    ]

    embeddings = [[1.0, 0.0, 0.0]]

    store.add(chunks, embeddings)

    # Save the vector store.
    store.save(tmp_path, mock_pipeline.embedding_model)

    # Load it through the pipeline.
    mock_pipeline.load(tmp_path)

    assert mock_pipeline.vector_store.index.ntotal == 1
    assert len(mock_pipeline.vector_store.documents) == 1

    # Verify that search works after loading.
    results = mock_pipeline.search("Artificial intelligence")

    assert len(results) == 1
    assert results[0]["text"] == chunks[0]["text"]
