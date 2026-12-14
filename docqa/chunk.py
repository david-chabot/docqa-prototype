"""
STEP 2 - CHUNKING: split each parsed document into small pieces ("chunks")
and label every chunk with where it came from.

Two separate things happen here, and it is worth keeping them apart:

  * WHERE WE SPLIT: at headings, so each chunk is one section about one
    topic. A section that is too long is split again at paragraph (and if
    necessary sentence) boundaries so no chunk exceeds MAX_CHUNK_CHARS.

  * WHAT WE RECORD: the metadata on each chunk - document title, file,
    section heading, page number, and a link. We do not split on these; they
    are labels. They are what makes the citation at the end possible, and
    they can only be captured here, while we still know which part of which
    file the text came from.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import List, Optional

from .parse import ParsedDocument

# Upper limit on chunk length, in characters. Small chunks make citations
# precise and keep the prompt to the LLM short; chunks that are too small
# lose the surrounding context. Around 1,000 characters (a few paragraphs)
# is a common starting point, to be tuned against the test set.
MAX_CHUNK_CHARS = 1000

# A Markdown heading: one to six "#" characters, a space, then the heading.
MARKDOWN_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")

# A numbered heading as found in plain text and PDFs, e.g. "3. Getting paid"
# or "2.1 Scope". Plain text has no heading markup, so this is a heuristic:
# a short line that starts with a number and does not end like a sentence.
NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s+[A-Z][^.!?]{0,70}$")


@dataclass
class Chunk:
    """One piece of a document, plus the metadata needed to cite it."""

    id: int               # position in the overall list of chunks
    text: str             # the actual words
    doc_title: str        # e.g. "Harbourline Employee Handbook"
    file: str             # e.g. "docs/employee_handbook.md"
    section: str          # heading the text sits under, e.g. "Sickness absence"
    page: Optional[int]   # page the section starts on (PDFs only)
    link: str             # something a person can open to read the original

    @property
    def search_text(self) -> str:
        """
        The text we actually index for searching: the chunk with its document
        title and section heading put in front. Without this, a chunk that
        says "Submit form HR-207 before 31 March" has lost the fact that it
        is about carrying over leave; the heading puts that context back.
        """
        return f"{self.doc_title} - {self.section}\n{self.text}"

    @property
    def citation(self) -> str:
        """Short human-readable source label, e.g. for a list of sources."""
        label = f"{self.doc_title}, section \"{self.section}\""
        if self.page is not None:
            label += f", page {self.page}"
        return label


def chunk_document(doc: ParsedDocument, first_id: int = 0) -> List[Chunk]:
    """Split one parsed document into chunks. IDs start at first_id."""
    is_markdown = doc.path.suffix.lower() == ".md"
    chunks: List[Chunk] = []

    # Walk through the lines, collecting text until the next heading. Each
    # time a heading appears, everything collected so far becomes a section.
    section_heading = "Introduction"   # for text before the first heading
    section_page: Optional[int] = None
    paragraphs: List[str] = []         # finished paragraphs in this section
    current: List[str] = []            # lines of the paragraph being built

    def end_paragraph() -> None:
        if current:
            paragraphs.append(" ".join(current))
            current.clear()

    def end_section() -> None:
        end_paragraph()
        for text in _pack_paragraphs(paragraphs):
            chunks.append(
                Chunk(
                    id=first_id + len(chunks),
                    text=text,
                    doc_title=doc.title,
                    file=str(doc.path),
                    section=section_heading,
                    page=section_page,
                    link=_make_link(doc, section_heading, section_page),
                )
            )
        paragraphs.clear()

    seen_title = False
    for line in doc.lines:
        text = line.text.strip()

        # The first non-empty line is the document title (see parse.py). It
        # is already stored on every chunk, so skip it here.
        if text and not seen_title:
            seen_title = True
            continue

        heading = _heading_text(text, is_markdown)
        if heading is not None:
            end_section()              # close the previous section...
            section_heading = heading  # ...and start a new one
            section_page = line.page
        elif not text:
            end_paragraph()            # a blank line ends a paragraph
        else:
            if section_page is None:
                section_page = line.page
            current.append(text)

    end_section()  # do not forget the last section in the file
    return chunks


def _heading_text(text: str, is_markdown: bool) -> Optional[str]:
    """Return the heading's words if this line is a heading, otherwise None."""
    if is_markdown:
        match = MARKDOWN_HEADING.match(text)
        return match.group(2).strip() if match else None
    if NUMBERED_HEADING.match(text):
        # Drop the leading number: "3. Getting paid" -> "Getting paid".
        return re.sub(r"^\d+(\.\d+)*\.?\s+", "", text)
    return None


def _pack_paragraphs(paragraphs: List[str]) -> List[str]:
    """
    Group a section's paragraphs into chunks of at most MAX_CHUNK_CHARS.
    Most sections fit in one chunk. Long sections become several chunks,
    each of which keeps the same section heading in its metadata.
    """
    # First make sure no single piece is over the limit on its own.
    pieces: List[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= MAX_CHUNK_CHARS:
            pieces.append(paragraph)
        else:
            pieces.extend(_split_long_paragraph(paragraph))

    # Then fill each chunk with as many whole pieces as will fit.
    packed: List[str] = []
    current = ""
    for piece in pieces:
        if current and len(current) + len(piece) + 2 > MAX_CHUNK_CHARS:
            packed.append(current)
            current = piece
        else:
            current = f"{current}\n\n{piece}" if current else piece
    if current:
        packed.append(current)
    return packed


def _split_long_paragraph(paragraph: str) -> List[str]:
    """Split an over-long paragraph at sentence ends, never mid-sentence."""
    sentences = re.split(r"(?<=[.!?])\s+", paragraph)
    pieces: List[str] = []
    current = ""
    for sentence in sentences:
        if current and len(current) + len(sentence) + 1 > MAX_CHUNK_CHARS:
            pieces.append(current)
            current = sentence
        else:
            current = f"{current} {sentence}" if current else sentence
    if current:
        pieces.append(current)
    return pieces


def _make_link(doc: ParsedDocument, section: str, page: Optional[int]) -> str:
    """
    Build a link that takes a reader as close as possible to the source text:
      * PDF:      file.pdf#page=2          (browsers jump to that page)
      * Markdown: file.md#section-heading  (the usual heading-anchor style)
      * Text:     file.txt                 (no way to point inside the file)
    In a real system this would be the document's URL in the company's
    document store instead of a local file path.
    """
    path = doc.path.as_posix()
    suffix = doc.path.suffix.lower()
    if suffix == ".pdf" and page is not None:
        return f"{path}#page={page}"
    if suffix == ".md":
        anchor = re.sub(r"[^a-z0-9 -]", "", section.lower()).replace(" ", "-")
        return f"{path}#{anchor}"
    return path
