
import pytest

from src.preprocessing.cleaner import clean_text


def test_remove_extra_spaces():
    assert clean_text("Hello     world.") == "Hello world."


def test_normalize_line_endings():
    assert clean_text("Hello\r\nWorld\r\n") == "Hello\nWorld"


def test_collapse_multiple_blank_lines():
    assert clean_text("First.\n\n\n\nSecond.") == "First.\n\nSecond."


def test_remove_null_characters():
    assert clean_text("Hello\x00World") == "HelloWorld"


def test_preserve_markdown_headings():
    text = "# Introduction\n\nSome content."

    assert clean_text(text) == text


def test_preserve_code_block_indentation():
    text = "```python\n    print('hello')\n```"

    assert clean_text(text) == text


def test_empty_text():
    assert clean_text("") == ""
    assert clean_text("   \n  ") == ""


def test_invalid_input():
    with pytest.raises(TypeError):
        clean_text(None)
