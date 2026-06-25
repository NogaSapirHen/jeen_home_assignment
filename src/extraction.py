"""Extract clean text from supported documents (PDF, DOCX).

Uses a small factory keyed by file extension. To support a new format,
add one extractor function and register it in `_EXTRACTORS`.

Public API:
    extract_text(path) -> str   # clean, non-empty text or raises
"""

from __future__ import annotations

import os
import re
from typing import Callable

import pdfplumber
from docx import Document

from .errors import (
    FileNotFoundError_,
    NoTextExtracted,
    UnsupportedFileType,
)


def _clean_text(text: str) -> str:
    """Normalize whitespace while preserving paragraph boundaries.

    - collapse runs of spaces/tabs into a single space
    - strip trailing spaces on each line
    - collapse 3+ blank lines into a single blank line (paragraph break)
    """
    # Normalize Windows / Mac line endings.
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse spaces and tabs (but not newlines) into one space.
    text = re.sub(r"[ \t]+", " ", text)
    # Strip trailing spaces per line.
    text = re.sub(r" *\n", "\n", text)
    # Collapse 3+ newlines into exactly two (one blank line = paragraph break).
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _extract_pdf(path: str) -> str:
    """Extract text from every page of a PDF."""
    pages: list[str] = []
    with pdfplumber.open(path) as pdf:
        for page in pdf.pages:
            page_text = page.extract_text() or ""
            if page_text:
                pages.append(page_text)
    return "\n\n".join(pages)


def _extract_docx(path: str) -> str:
    """Extract text from a DOCX, joining paragraphs with blank lines."""
    document = Document(path)
    paragraphs = [p.text for p in document.paragraphs if p.text.strip()]
    return "\n\n".join(paragraphs)


# Factory: file extension -> extractor function.
_EXTRACTORS: dict[str, Callable[[str], str]] = {
    ".pdf": _extract_pdf,
    ".docx": _extract_docx,
}


def supported_extensions() -> list[str]:
    """Return the list of supported file extensions (for help text/errors)."""
    return sorted(_EXTRACTORS.keys())


def extract_text(path: str) -> str:
    """Extract clean text from a supported document.

    Raises:
        FileNotFoundError_: the path does not exist.
        UnsupportedFileType: the extension has no registered extractor.
        NoTextExtracted: the document parsed but yielded no usable text.
    """
    if not os.path.isfile(path):
        raise FileNotFoundError_(f"File not found: {path}")

    ext = os.path.splitext(path)[1].lower()
    extractor = _EXTRACTORS.get(ext)
    if extractor is None:
        raise UnsupportedFileType(
            f"Unsupported file type '{ext or '(none)'}'. "
            f"Supported types: {', '.join(supported_extensions())}."
        )

    raw_text = extractor(path)
    clean = _clean_text(raw_text)
    if not clean:
        raise NoTextExtracted(
            f"No extractable text found in '{path}'. "
            "The document may be empty or image-only (scanned)."
        )
    return clean
