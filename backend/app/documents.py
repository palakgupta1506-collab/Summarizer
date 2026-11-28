"""Page-aware PDF extraction and section-conscious passage chunking."""

from dataclasses import dataclass
from pathlib import Path
import re

import pymupdf as fitz

from app.models import Passage

MIN_PAGE_TEXT_CHARS = 40
DEFAULT_CHUNK_CHARS = 1200
DEFAULT_CHUNK_OVERLAP = 160


class PDFProcessingError(ValueError):
    """The uploaded file could not be read as a usable PDF."""


@dataclass(frozen=True)
class ExtractedPage:
    page_number: int
    page_label: str | None
    text: str


@dataclass(frozen=True)
class ExtractedDocument:
    metadata: dict[str, str]
    pages: list[ExtractedPage]
    pages_needing_ocr: list[int]


def extract_pdf(path: Path) -> ExtractedDocument:
    """Extract selectable text page by page; identify likely scanned image pages."""
    try:
        document = fitz.open(path)
    except (fitz.FileDataError, OSError, RuntimeError) as exc:
        raise PDFProcessingError(f"This file could not be opened as a PDF: {exc}") from exc

    with document:
        if document.needs_pass:
            raise PDFProcessingError("This PDF is password-protected. Remove the password and upload it again.")
        metadata = {
            key: str(value).strip()
            for key, value in (document.metadata or {}).items()
            if value is not None and str(value).strip()
        }
        pages: list[ExtractedPage] = []
        pages_needing_ocr: list[int] = []
        for index, page in enumerate(document):
            page_number = index + 1
            text = page.get_text("text", sort=True).strip()
            label = page.get_label() or None
            pages.append(ExtractedPage(page_number=page_number, page_label=label, text=text))
            if len(re.sub(r"\s+", "", text)) < MIN_PAGE_TEXT_CHARS and page.get_images(full=True):
                pages_needing_ocr.append(page_number)
    return ExtractedDocument(metadata=metadata, pages=pages, pages_needing_ocr=pages_needing_ocr)


def chunk_document(
    paper_id: str,
    document: ExtractedDocument,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_chars: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Passage]:
    """Split text without crossing page or detected section boundaries."""
    if chunk_chars < 200:
        raise ValueError("Chunk size must be at least 200 characters.")
    if overlap_chars < 0 or overlap_chars >= chunk_chars:
        raise ValueError("Chunk overlap must be non-negative and smaller than the chunk size.")

    passages: list[Passage] = []
    current_section: str | None = None
    for page in document.pages:
        sections, current_section = _sections(page.text, current_section)
        for heading, section_text in sections:
            for chunk in _overlapping_chunks(section_text, chunk_chars, overlap_chars):
                if not chunk:
                    continue
                chunk_index = len(passages)
                passages.append(Passage(
                    passage_id=f"{paper_id}:{chunk_index}",
                    paper_id=paper_id,
                    page_number=page.page_number,
                    page_label=page.page_label,
                    section_heading=heading,
                    chunk_index=chunk_index,
                    text=chunk,
                ))
    return passages


def _sections(text: str, initial_heading: str | None) -> tuple[list[tuple[str | None, str]], str | None]:
    sections: list[tuple[str | None, str]] = []
    heading = initial_heading
    body: list[str] = []

    def flush() -> None:
        content = "\n".join(body).strip()
        if content:
            sections.append((heading, content))
        body.clear()

    for line in text.splitlines():
        cleaned = " ".join(line.split())
        if _looks_like_heading(cleaned):
            flush()
            heading = cleaned
        elif cleaned:
            body.append(cleaned)
        elif body and body[-1] != "":
            body.append("")
    flush()
    return sections, heading


def _looks_like_heading(line: str) -> bool:
    if not line or len(line) > 100 or line[-1:] in ".,;:!?":
        return False
    normalized = re.sub(r"^\d+(?:\.\d+)*\s+", "", line).strip()
    known = {
        "abstract", "introduction", "background", "related work", "methods", "methodology",
        "materials and methods", "results", "discussion", "conclusion", "conclusions",
        "limitations", "references", "acknowledgements", "acknowledgments",
    }
    if normalized.casefold() in known:
        return True
    if re.match(r"^\d+(?:\.\d+)*\s+\S", line):
        return len(line.split()) <= 12
    letters = [character for character in line if character.isalpha()]
    if letters and all(character.isupper() for character in letters) and len(line.split()) <= 12:
        return True
    words = line.split()
    return len(words) <= 10 and all(word[:1].isupper() for word in words) and len(letters) > 0


def _overlapping_chunks(text: str, chunk_chars: int, overlap_chars: int) -> list[str]:
    normalized = re.sub(r"[ \t]+", " ", text).strip()
    if not normalized:
        return []
    chunks: list[str] = []
    start = 0
    while start < len(normalized):
        end = min(start + chunk_chars, len(normalized))
        if end < len(normalized):
            boundary = max(normalized.rfind(" ", start + chunk_chars // 2, end), normalized.rfind("\n", start + chunk_chars // 2, end))
            if boundary > start:
                end = boundary
        chunk = normalized[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(normalized):
            break
        next_start = max(start + 1, end - overlap_chars)
        while next_start < end and normalized[next_start].isspace():
            next_start += 1
        start = next_start
    return chunks
