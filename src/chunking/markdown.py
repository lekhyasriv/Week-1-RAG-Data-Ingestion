
from markdown_it import MarkdownIt

from src.chunking.base import BaseChunker


class MarkdownChunker(BaseChunker):

    def __init__(self, chunk_size: int = 500, overlap: int = 50):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.parser = MarkdownIt()

    def chunk(
        self,
        text: str,
        metadata: dict | None = None
    ) -> list[dict]:

        if not text:
            return []

        tokens = self.parser.parse(text)

        sections = []
        current_heading = None
        current_level = None
        current_content = []

        def save_section():
            if current_content:
                sections.append({
                    "heading": current_heading,
                    "heading_level": current_level,
                    "text": "\n".join(current_content)
                })

        index = 0

        while index < len(tokens):

            token = tokens[index]

            if token.type == "heading_open":

                save_section()
                current_content.clear()

                current_level = int(token.tag[1])

                if index + 1 < len(tokens):
                    current_heading = tokens[index + 1].content

                index += 3
                continue

            if token.type == "inline":
                if token.content:
                    current_content.append(token.content)

            elif token.type in ("fence", "code_block"):
                if token.content:
                    current_content.append(token.content.rstrip())

            index += 1

        save_section()

        chunks = []
        step = self.chunk_size - self.overlap

        for section in sections:

            content = section["text"]

            for start in range(0, len(content), step):

                chunk_text = content[start:start + self.chunk_size]
                chunk_id = len(chunks)

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        **(metadata or {}),
                        "chunk_id": chunk_id,
                        "chunking_strategy": "markdown",
                        "heading": section["heading"],
                        "heading_level": section["heading_level"]
                    }
                })

        return chunks


class MarkdownChunker(BaseChunker):

    def __init__(self, chunk_size: int = 500, overlap: int = 50):

        if chunk_size <= 0:
            raise ValueError("Chunk size must be positive.")

        if overlap < 0 or overlap >= chunk_size:
            raise ValueError(
                "Overlap must be non-negative and smaller than chunk size."
            )

        self.chunk_size = chunk_size
        self.overlap = overlap
        self.parser = MarkdownIt()

    def chunk(
        self,
        text: str,
        metadata: dict | None = None
    ) -> list[dict]:

        if not text:
            return []

        tokens = self.parser.parse(text)

        sections = []
        current_heading = None
        current_level = None
        current_content = []

        def save_section():
            if current_content:
                sections.append({
                    "heading": current_heading,
                    "heading_level": current_level,
                    "text": "\n".join(current_content)
                })

        index = 0

        while index < len(tokens):

            token = tokens[index]

            if token.type == "heading_open":

                save_section()
                current_content.clear()

                current_level = int(token.tag[1])

                if index + 1 < len(tokens):
                    current_heading = tokens[index + 1].content

                index += 3
                continue

            if token.type == "inline":
                if token.content:
                    current_content.append(token.content)

            elif token.type in ("fence", "code_block"):
                if token.content:
                    current_content.append(token.content.rstrip())

            index += 1

        save_section()

        chunks = []
        step = self.chunk_size - self.overlap

        for section in sections:

            content = section["text"]

            for start in range(0, len(content), step):

                chunk_text = content[start:start + self.chunk_size]
                chunk_id = len(chunks)

                chunks.append({
                    "chunk_id": chunk_id,
                    "text": chunk_text,
                    "metadata": {
                        **(metadata or {}),
                        "chunk_id": chunk_id,
                        "chunking_strategy": "markdown",
                        "heading": section["heading"],
                        "heading_level": section["heading_level"]
                    }
                })

        return chunks
