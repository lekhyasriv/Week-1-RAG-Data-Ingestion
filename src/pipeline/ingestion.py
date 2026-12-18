
from pathlib import Path

from src.document_loader.loader import load_document
from src.preprocessing.cleaner import clean_text
from src.chunking.registry import get_chunker
from src.embeddings.embedder import TextEmbedder
from src.vector_store.store import FAISSVectorStore


class IngestionPipeline:

    def __init__(
        self,
        strategy: str = "recursive",
        chunk_size: int = 500,
        overlap: int = 50,
        embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        batch_size: int = 32
    ):

        self.strategy = strategy
        self.chunk_size = chunk_size
        self.embedding_model = embedding_model
        self.overlap = overlap

        self.embedder = TextEmbedder(
            model_name=embedding_model,
            batch_size=batch_size
        )

        # Pass the same embedder to semantic chunking.
        chunker_kwargs = {
            "chunk_size": chunk_size,
            "overlap": overlap
        }

        if strategy.lower() == "semantic":
            chunker_kwargs["embedding_function"] = self.embedder.embed

        self.chunker = get_chunker(strategy, **chunker_kwargs)

        self.vector_store = None

    def ingest(self, file_path: str | Path) -> dict:

        # 1. Load document
        document = load_document(file_path)

        # 2. Clean extracted text
        cleaned_text = clean_text(document["text"])

        if not cleaned_text:
            raise ValueError("Document contains no usable text.")

        # 3. Split document into chunks
        chunks = self.chunker.chunk(
            cleaned_text,
            metadata=document["metadata"]
        )

        if not chunks:
            raise ValueError("Chunking produced no chunks.")

        # 4. Generate embeddings
        texts = [chunk["text"] for chunk in chunks]
        embeddings = self.embedder.embed(texts)

        # 5. Create or update FAISS vector store
        if self.vector_store is None:
            dimension = len(embeddings[0])
            self.vector_store = FAISSVectorStore(dimension)

        self.vector_store.add(chunks, embeddings)

        return {
            "file_name": document["metadata"]["file_name"],
            "strategy": self.strategy,
            "total_chunks": len(chunks),
            "embedding_dimension": len(embeddings[0]),
            "vector_count": self.vector_store.index.ntotal,
            "chunks": chunks
        }

    def search(self, query: str, top_k: int = 5) -> list[dict]:

        if self.vector_store is None:
            raise RuntimeError(
                "No documents have been ingested yet."
            )

        if not isinstance(query, str) or not query.strip():
            raise ValueError("Search query cannot be empty.")

        query_embedding = self.embedder.embed([query])[0]

        return self.vector_store.search(
            query_embedding,
            top_k=top_k
        )

    def save(self, directory: str | Path) -> None:

        if self.vector_store is None:
            raise RuntimeError("No documents to save.")

        self.vector_store.save(directory, self.embedding_model)

    def load(self, directory: str | Path) -> None:

        self.vector_store = FAISSVectorStore.load(
            directory, self.embedding_model
        )
