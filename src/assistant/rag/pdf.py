"""Text extraction from PDFs with pypdf, one entry per page (1-based page numbers)."""

from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import NamedTuple

from pypdf import PasswordType, PdfReader

logger = logging.getLogger(__name__)

_HORIZONTAL_WS = re.compile(r"[ \t\f\v  -​  　]+")
_MANY_BLANK_LINES = re.compile(r"\n{3,}")


class PdfExtractionError(Exception):
    """The PDF cannot be read (broken, encrypted) or contains no extractable text."""


class PageText(NamedTuple):
    """Text of one PDF page. `page` is 1-based, as printed in citations."""

    page: int
    text: str


def normalize_whitespace(text: str) -> str:
    """Light cleanup: unify line breaks, collapse spaces per line, at most one blank line."""
    text = text.replace("\x00", "").replace("\r\n", "\n").replace("\r", "\n")
    lines = (_HORIZONTAL_WS.sub(" ", line).strip() for line in text.split("\n"))
    return _MANY_BLANK_LINES.sub("\n\n", "\n".join(lines)).strip()


def _open(path: Path) -> PdfReader:
    try:
        reader = PdfReader(path)
    except FileNotFoundError as exc:
        raise PdfExtractionError(f"{path}: file not found") from exc
    except Exception as exc:  # pypdf raises many different errors for broken files
        raise PdfExtractionError(f"{path}: not a readable PDF ({exc})") from exc

    if reader.is_encrypted:
        # Many PDFs only carry an owner password (empty user password) and open fine.
        try:
            result = reader.decrypt("")
        except Exception as exc:
            raise PdfExtractionError(f"{path}: encrypted PDF cannot be decrypted ({exc})") from exc
        if result == PasswordType.NOT_DECRYPTED:
            raise PdfExtractionError(f"{path}: PDF is password-protected")
    return reader


def extract_pages(path: str | Path) -> list[PageText]:
    """Extract the text of every page that has any; empty pages are skipped.

    Raises `PdfExtractionError` if the file is unreadable, password-protected or has no
    extractable text at all (e.g. a scanned PDF without OCR).
    """
    path = Path(path)
    reader = _open(path)

    try:
        pages = reader.pages
        page_count = len(pages)
    except Exception as exc:
        raise PdfExtractionError(f"{path}: cannot read page tree ({exc})") from exc

    result: list[PageText] = []
    for index in range(page_count):
        try:
            raw = pages[index].extract_text() or ""
        except Exception as exc:  # one broken page should not lose the whole document
            logger.warning("%s: skipping page %d, text extraction failed: %s", path, index + 1, exc)
            continue
        text = normalize_whitespace(raw)
        if text:
            result.append(PageText(page=index + 1, text=text))

    if not result:
        raise PdfExtractionError(f"{path}: no extractable text in {page_count} page(s)")
    return result
