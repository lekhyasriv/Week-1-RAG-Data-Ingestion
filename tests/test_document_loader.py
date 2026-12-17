
import pytest

from src.document_loader.loader import load_document


def test_load_txt_file(tmp_path):
    file = tmp_path / "sample.txt"
    file.write_text("This is a text document.", encoding="utf-8")

    result = load_document(file)

    assert result["text"] == "This is a text document."
    assert result["metadata"]["file_type"] == "txt"
    assert result["metadata"]["file_name"] == "sample.txt"
    assert result["metadata"]["page_count"] is None


def test_load_markdown_file(tmp_path):
    file = tmp_path / "sample.md"
    file.write_text("# Heading\n\nSome content.", encoding="utf-8")

    result = load_document(file)

    assert result["text"] == "# Heading\n\nSome content."
    assert result["metadata"]["file_type"] == "md"


def test_file_not_found():
    with pytest.raises(FileNotFoundError):
        load_document("missing.txt")


def test_unsupported_file_type(tmp_path):
    file = tmp_path / "sample.docx"
    file.write_text("Some content.")

    with pytest.raises(ValueError, match="Unsupported file format"):
        load_document(file)


def test_path_is_directory(tmp_path):
    with pytest.raises(ValueError, match="not a file"):
        load_document(tmp_path)


def test_load_pdf_file(tmp_path, monkeypatch):
    from src.document_loader import loader

    file = tmp_path / "sample.pdf"
    file.write_bytes(b"fake pdf content")

    class FakePage:
        def __init__(self, text):
            self.text = text

        def extract_text(self):
            return self.text

    class FakeReader:
        def __init__(self, path):
            self.pages = [
                FakePage("First page content."),
                FakePage("Second page content.")
            ]

    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    result = load_document(file)

    assert result["text"] == (
        "First page content.\n\nSecond page content."
    )
    assert result["metadata"]["file_type"] == "pdf"
    assert result["metadata"]["page_count"] == 2


def test_pdf_page_without_extractable_text(tmp_path, monkeypatch):
    from src.document_loader import loader

    file = tmp_path / "empty.pdf"
    file.write_bytes(b"fake pdf content")

    class FakePage:
        def extract_text(self):
            return None

    class FakeReader:
        def __init__(self, path):
            self.pages = [FakePage()]

    monkeypatch.setattr(loader, "PdfReader", FakeReader)

    result = load_document(file)

    assert result["text"] == ""
    assert result["metadata"]["page_count"] == 1
