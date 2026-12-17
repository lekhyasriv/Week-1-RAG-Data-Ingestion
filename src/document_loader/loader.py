
from pathlib import Path

from pypdf import PdfReader


SUPPORTED_EXTENSIONS = {".txt", ".md", ".pdf"}


def load_document(file_path: str | Path) -> dict:
    """
    Load a TXT, Markdown, or PDF document.

    Returns:
        {
            "text": extracted document text,
            "metadata": document information
        }
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")

    if not path.is_file():
        raise ValueError(f"Path is not a file: {path}")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {', '.join(sorted(SUPPORTED_EXTENSIONS))}"
        )

    page_count = None

    if extension in {".txt", ".md"}:
        text = path.read_text(encoding="utf-8")

    else:
        reader = PdfReader(str(path))
        page_count = len(reader.pages)

        pages = []

        for page in reader.pages:
            page_text = page.extract_text() or ""
            pages.append(page_text)

        text = "\n\n".join(pages)

    return {
        "text": text,
        "metadata": {
            "source": str(path.resolve()),
            "file_name": path.name,
            "file_type": extension.lstrip("."),
            "page_count": page_count
        }
    }
