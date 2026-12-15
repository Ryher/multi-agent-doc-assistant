"""Split page texts into overlapping chunks.

Chunks never span pages, so page citations are exact.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import TYPE_CHECKING

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pydantic import BaseModel, ConfigDict

from assistant.rag.pdf import PageText

if TYPE_CHECKING:
    from assistant.config import Settings


class Chunk(BaseModel):
    """One piece of a document as stored in the index."""

    model_config = ConfigDict(frozen=True)

    source: str  # path relative to the docs dir, forward slashes
    page: int  # 1-based
    chunk_index: int  # running number within the document, starting at 0
    text: str


class Chunker:
    """Per-page `RecursiveCharacterTextSplitter` (character-based sizes)."""

    def __init__(self, chunk_size: int, chunk_overlap: int) -> None:
        if chunk_size < 1:
            raise ValueError("chunk_size must be positive")
        if not 0 <= chunk_overlap < chunk_size:
            raise ValueError("chunk_overlap must be >= 0 and smaller than chunk_size")
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self._splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size, chunk_overlap=chunk_overlap
        )

    @classmethod
    def from_settings(cls, settings: Settings) -> Chunker:
        return cls(settings.chunk_size, settings.chunk_overlap)

    def split(self, source: str, pages: Iterable[PageText]) -> list[Chunk]:
        """Chunk all pages of one document; `chunk_index` runs across the whole document."""
        chunks: list[Chunk] = []
        for page in pages:
            for text in self._splitter.split_text(page.text):
                if text.strip():
                    chunks.append(
                        Chunk(source=source, page=page.page, chunk_index=len(chunks), text=text)
                    )
        return chunks
