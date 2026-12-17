
from src.chunking.base import BaseChunker


class FixedSizeChunker(BaseChunker):

    def __init__(self, chunk_size: int = 500, overlap: int = 50):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size.")

        self.chunk_size = chunk_size
        self.overlap = overlap

    def chunk(self, text: str, metadata: dict | None = None) -> list[dict]:

        if not text:
            return []

        chunks = []
        step = self.chunk_size - self.overlap

        for start in range(0, len(text), step):

            chunk_text = text[start:start + self.chunk_size]

            chunks.append({
                "chunk_id": len(chunks),
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": len(chunks),
                    "chunking_strategy": "fixed_size"
                }
            })

        return chunks
