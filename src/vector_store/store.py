
import json
from pathlib import Path

import faiss
import numpy as np


class FAISSVectorStore:

    def __init__(self, dimension: int):

        if dimension <= 0:
            raise ValueError("Embedding dimension must be positive.")

        self.dimension = dimension
        self.index = faiss.IndexFlatIP(dimension)
        self.documents = []

    def add(
        self,
        chunks: list[dict],
        embeddings: list[list[float]]
    ) -> None:

        if len(chunks) != len(embeddings):
            raise ValueError(
                "Number of chunks must match number of embeddings."
            )

        if not chunks:
            return

        vectors = np.asarray(embeddings, dtype=np.float32)

        if vectors.ndim != 2 or vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Expected embeddings with dimension {self.dimension}."
            )

        if not np.isfinite(vectors).all():
            raise ValueError("Embeddings must contain finite values.")

        if np.any(np.linalg.norm(vectors, axis=1) == 0):
            raise ValueError("Zero vectors cannot be indexed.")

        # Validate all chunks before modifying the store.
        new_documents = []

        for chunk in chunks:
            if not isinstance(chunk, dict) or not isinstance(
                chunk.get("text"), str
            ):
                raise ValueError("Every chunk must contain text.")

            metadata = chunk.get("metadata", {})

            if not isinstance(metadata, dict):
                raise ValueError("Chunk metadata must be a dictionary.")

            new_documents.append({
                "text": chunk["text"],
                "metadata": metadata
            })

        # Normalize vectors so inner product equals cosine similarity.
        faiss.normalize_L2(vectors)

        self.index.add(vectors)
        self.documents.extend(new_documents)

    def search(
        self,
        query_embedding: list[float],
        top_k: int = 5
    ) -> list[dict]:

        if top_k <= 0:
            raise ValueError("top_k must be positive.")

        query = np.asarray(
            query_embedding,
            dtype=np.float32
        ).reshape(1, -1)

        if query.shape[1] != self.dimension:
            raise ValueError(
                f"Expected query dimension {self.dimension}."
            )

        if not np.isfinite(query).all():
            raise ValueError("Query embedding must contain finite values.")

        if np.linalg.norm(query) == 0:
            raise ValueError("Query embedding cannot be a zero vector.")

        if self.index.ntotal == 0:
            return []

        faiss.normalize_L2(query)

        scores, indices = self.index.search(
            query,
            min(top_k, self.index.ntotal)
        )

        results = []

        for score, index in zip(scores[0], indices[0]):

            if index == -1:
                continue

            document = self.documents[index]

            results.append({
                "text": document["text"],
                "metadata": document["metadata"],
                "score": float(score)
            })

        return results

    def save(self, directory: str | Path, embedding_model: str) -> None:

        directory = Path(directory)
        directory.mkdir(parents=True, exist_ok=True)

        faiss.write_index(
            self.index,
            str(directory / "index.faiss")
        )

        with open(directory / "metadata.json", "w", encoding="utf-8") as file:
            json.dump({"embedding_model": embedding_model}, file, indent=2)

        with open(
            directory / "documents.json",
            "w",
            encoding="utf-8"
        ) as file:
            json.dump(
                self.documents,
                file,
                ensure_ascii=False,
                indent=2
            )

    @classmethod
    def load(cls, directory: str | Path, embedding_model: str):

        directory = Path(directory)

        index_path = directory / "index.faiss"
        documents_path = directory / "documents.json"

        if not index_path.exists() or not documents_path.exists():
            raise FileNotFoundError(
                "FAISS index or document metadata file not found."
            )

        metadata_path = directory / "metadata.json"

        if not metadata_path.exists():
            raise FileNotFoundError("Embedding model metadata not found.")

        with open(metadata_path, encoding="utf-8") as file:
            metadata = json.load(file)

        stored_model = metadata.get("embedding_model")

        if stored_model != embedding_model:
            raise ValueError(
                f"Embedding model mismatch: store uses {stored_model}, "
                f"but pipeline uses {embedding_model}."
            )

        index = faiss.read_index(str(index_path))

        with open(documents_path, encoding="utf-8") as file:
            documents = json.load(file)

        if len(documents) != index.ntotal:
            raise ValueError(
                "Stored document count does not match FAISS index."
            )

        store = cls(index.d)
        store.index = index
        store.documents = documents

        return store
