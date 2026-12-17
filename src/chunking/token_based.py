
import tiktoken

from src.chunking.base import BaseChunker


class TokenBasedChunker(BaseChunker):

    def __init__(
        self,
        chunk_size: int = 500,
        overlap: int = 50,
        encoding_name: str = "cl100k_base"
    ):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.encoding = tiktoken.get_encoding(encoding_name)

    def chunk(
        self,
        text: str,
        metadata: dict | None = None
    ) -> list[dict]:

        if not text:
            return []

        tokens = self.encoding.encode(text)
        step = self.chunk_size - self.overlap

        chunks = []

        for start in range(0, len(tokens), step):

            end = min(start + self.chunk_size, len(tokens))
            token_chunk = tokens[start:end]

            chunk_text = self.encoding.decode(token_chunk)

            chunk_id = len(chunks)

            chunks.append({
                "chunk_id": chunk_id,
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": chunk_id,
                    "chunking_strategy": "token_based",
                    "token_count": len(token_chunk),
                    "token_start": start,
                    "token_end": end
                }
            })

        return chunks
