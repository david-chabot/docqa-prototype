"""
STEP 1 - PARSING: turn a file of any supported type into plain lines of text.

Every later step works on text, so the parser's only job is to hide the
difference between file types. Whatever the input (.md, .txt, .pdf), the
output has the same shape: a title plus a list of lines, where each line
remembers which page it came from (PDFs only). That page number is the first
piece of "where did this come from" information we record, and it is carried
all the way through to the citation shown to the user.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from pypdf import PdfReader

# File types this prototype can read. Add a new type by writing one more
# _parse_xxx function below and registering it in parse_document().
SUPPORTED_SUFFIXES = {".md", ".txt", ".pdf"}


@dataclass
class Line:
    """One line of text from a document."""

    text: str
    page: Optional[int]  # 1-based page number for PDFs; None for .md and .txt


@dataclass
class ParsedDocument:
    """A whole document after parsing: still unsplit, but now plain text."""

    path: Path        # where the file lives, so citations can link back to it
    title: str        # human-readable name, e.g. "Harbourline Employee Handbook"
    lines: List[Line]


def parse_document(path: Path) -> ParsedDocument:
    """Read one file and return its text in the common ParsedDocument shape."""
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        lines = _parse_pdf(path)
    elif suffix in (".md", ".txt"):
        lines = _parse_text(path)
    else:
        raise ValueError(f"Unsupported file type: {path.name}")
    return ParsedDocument(path=path, title=_find_title(path, lines), lines=lines)


def _parse_text(path: Path) -> List[Line]:
    """Markdown and plain text are already text: just split into lines."""
    content = path.read_text(encoding="utf-8")
    return [Line(text=raw.rstrip(), page=None) for raw in content.splitlines()]


def _parse_pdf(path: Path) -> List[Line]:
    """
    Pull the text out of a PDF one page at a time, keeping the page number.

    This only works for PDFs that contain real text. A scanned PDF is just
    pictures of pages and would come back empty; it would need OCR (optical
    character recognition) first, which this prototype does not do.
    """
    lines: List[Line] = []
    reader = PdfReader(str(path))
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        for raw in page_text.splitlines():
            lines.append(Line(text=raw.rstrip(), page=page_number))
    return lines


def _find_title(path: Path, lines: List[Line]) -> str:
    """
    Use the first non-empty line as the document's title (dropping a leading
    Markdown "#"). If the file is empty, fall back to the file name.
    """
    for line in lines:
        text = line.text.strip()
        if text:
            return text.lstrip("#").strip()
    return path.stem.replace("_", " ").title()
