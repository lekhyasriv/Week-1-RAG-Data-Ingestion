
import re


def clean_text(text: str) -> str:
    """
    Clean extracted document text without removing
    meaningful paragraph structure or Markdown formatting.
    """

    if not isinstance(text, str):
        raise TypeError("Input text must be a string.")

    if not text.strip():
        return ""

    # Normalize line endings and remove null characters
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = text.replace("\x00", "")

    lines = text.split("\n")
    cleaned_lines = []

    inside_code_block = False
    previous_blank = False

    for line in lines:

        stripped = line.strip()

        # Detect Markdown fenced code blocks
        if stripped.startswith("```") or stripped.startswith("~~~"):
            inside_code_block = not inside_code_block

        if inside_code_block:
            cleaned_lines.append(line.rstrip())
            previous_blank = not stripped
            continue

        # Normalize whitespace outside code blocks
        line = re.sub(r"[ \t]+", " ", line).strip()

        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
        else:
            cleaned_lines.append(line)
            previous_blank = False

    return "\n".join(cleaned_lines).strip()
