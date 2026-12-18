
from src.chunking.base import BaseChunker


class RecursiveChunker(BaseChunker):

    def __init__(self, chunk_size: int = 500, overlap: int = 50):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.separators = ["\n\n", "\n", ". ", " ", ""]

    def _split_text(self, text: str, max_size: int, separators: list[str]) -> list[str]:

        if len(text) <= max_size:
            return [text]

        if not separators:
            return [
                text[i:i + max_size]
                for i in range(0, len(text), max_size)
            ]

        separator = separators[0]

        if separator == "":
            return [
                text[i:i + max_size]
                for i in range(0, len(text), max_size)
            ]

        if separator not in text:
            return self._split_text(text, max_size, separators[1:])

        parts = text.split(separator)
        pieces = []

        for i, part in enumerate(parts):

            piece = part if i == 0 else separator + part

            if not piece:
                continue

            if len(piece) > max_size:
                pieces.extend(
                    self._split_text(piece, max_size, separators[1:])
                )
            else:
                pieces.append(piece)

        return pieces

    def chunk(
        self,
        text: str,
        metadata: dict | None = None
    ) -> list[dict]:

        if not isinstance(text, str):
            raise TypeError("Text must be a string.")

        if not text.strip():
            return []

        # Reserve space for overlap in every chunk.
        content_size = self.chunk_size - self.overlap

        pieces = self._split_text(
            text,
            content_size,
            self.separators
        )

        # Combine pieces without losing source characters.
        content_chunks = []
        current = ""

        for piece in pieces:

            if len(current) + len(piece) <= content_size:
                current += piece

            else:
                if current:
                    content_chunks.append(current)

                current = piece

        if current:
            content_chunks.append(current)

        # Add overlap from the previous output chunk.
        final_chunks = []

        for content in content_chunks:

            if not final_chunks or self.overlap == 0:
                final_chunks.append(content)

            else:
                previous = final_chunks[-1]
                start = len(previous) - self.overlap
                prefix = previous[start:]

                if start > 0 and not previous[start - 1].isspace():
                    boundary = next(
                        (i for i, char in enumerate(prefix) if char.isspace()),
                        None
                    )
                    if boundary is not None:
                        prefix = prefix[boundary + 1:]

                final_chunks.append(prefix + content)

        # Attach metadata.
        results = []

        for index, chunk_text in enumerate(final_chunks):

            results.append({
                "chunk_id": index,
                "text": chunk_text,
                "metadata": {
                    **(metadata or {}),
                    "chunk_id": index,
                    "chunking_strategy": "recursive"
                }
            })

        return results
