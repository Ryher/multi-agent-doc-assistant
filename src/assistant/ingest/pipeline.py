"""Indexing steps of the ingestor: hash, index or remove one file, reconcile disk and index.

All functions are synchronous and must not run concurrently against the same store (the
watcher processes everything on one thread).
"""

from __future__ import annotations

import hashlib
import logging
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from assistant.rag.chunking import Chunker
from assistant.rag.pdf import PdfExtractionError, extract_pages
from assistant.rag.store import DocumentStore, source_from_path

logger = logging.getLogger(__name__)

# pypdf logs harmless "Ignoring wrong pointing object" warnings for many real-world PDFs.
logging.getLogger("pypdf").setLevel(logging.ERROR)

_HASH_BLOCK_SIZE = 1024 * 1024
# Minimum time between two progress lines while one large document is being embedded.
PROGRESS_LOG_SECONDS = 15.0


@dataclass(frozen=True)
class IndexResult:
    """Outcome of `index_file`."""

    source: str
    status: Literal["indexed", "skipped"]
    pages: int = 0  # pages with extractable text
    chunks: int = 0
    seconds: float = 0.0


@dataclass
class ReconcileSummary:
    """Outcome of `reconcile`. `failed` maps source -> error message."""

    indexed: list[str] = field(default_factory=list)
    skipped: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    interrupted: bool = False
    seconds: float = 0.0

    @property
    def ok(self) -> bool:
        return not self.failed and not self.interrupted


def is_pdf(path: str | Path) -> bool:
    """True for `*.pdf` paths (case-insensitive)."""
    return Path(path).suffix.lower() == ".pdf"


def find_pdfs(docs_dir: Path) -> list[Path]:
    """All PDF files below `docs_dir` (recursive), sorted."""
    return sorted(p for p in docs_dir.rglob("*") if is_pdf(p) and p.is_file())


def file_sha256(path: str | Path) -> str:
    """SHA-256 of the file content, read in blocks (10-K reports are several MB)."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        while block := fh.read(_HASH_BLOCK_SIZE):
            digest.update(block)
    return digest.hexdigest()


class _ProgressLogger:
    """`progress` callback for `DocumentStore.upsert_document`: logs at most every N seconds."""

    def __init__(self, source: str, interval: float | None = None) -> None:
        self.source = source
        self.interval = PROGRESS_LOG_SECONDS if interval is None else interval
        self.start = time.monotonic()
        self.last = self.start

    def __call__(self, done: int, total: int) -> None:
        now = time.monotonic()
        if done < total and now - self.last >= self.interval:
            self.last = now
            elapsed = now - self.start
            eta = elapsed / done * (total - done)
            logger.info(
                "%s: embedded %d/%d chunks (%.0f%%, %.0f s, ~%.0f s left)",
                self.source,
                done,
                total,
                100 * done / total,
                elapsed,
                eta,
            )


def index_file(store: DocumentStore, chunker: Chunker, docs_dir: Path, path: Path) -> IndexResult:
    """Index one PDF unless the index already holds exactly this file content.

    The stored `file_hash` is compared with the current SHA-256; on a match nothing happens.
    Otherwise the document is extracted, chunked and upserted (which replaces any older
    version completely). If the PDF cannot be read, an older indexed version of the same
    source is deleted (the index must not answer from content that is no longer on disk) and
    `PdfExtractionError` is raised. Other errors (I/O, Qdrant) propagate unchanged.
    """
    start = time.monotonic()
    source = source_from_path(path, docs_dir)
    file_hash = file_sha256(path)
    if store.get_file_hash(source) == file_hash:
        logger.debug("%s: unchanged, skipped", source)
        return IndexResult(source=source, status="skipped")

    logger.info("%s: indexing (%.1f MB)", source, path.stat().st_size / 1e6)
    try:
        pages = extract_pages(path)
    except PdfExtractionError:
        removed = store.delete_document(source)
        if removed:
            logger.warning("%s: removed %d chunks of the previous version", source, removed)
        raise
    chunks = chunker.split(source, pages)
    extracted = time.monotonic()
    logger.info(
        "%s: %d pages with text, %d chunks (extracted in %.1f s), embedding ...",
        source,
        len(pages),
        len(chunks),
        extracted - start,
    )
    store.upsert_document(source, file_hash, chunks, progress=_ProgressLogger(source))
    seconds = time.monotonic() - start
    logger.info(
        "%s: indexed %d pages / %d chunks in %.1f s", source, len(pages), len(chunks), seconds
    )
    return IndexResult(
        source=source, status="indexed", pages=len(pages), chunks=len(chunks), seconds=seconds
    )


def remove_file(store: DocumentStore, docs_dir: Path, path: Path) -> int:
    """Delete all chunks of a file (that no longer exists). Returns the number of chunks."""
    source = source_from_path(path, docs_dir)
    removed = store.delete_document(source)
    if removed:
        logger.info("%s: removed from index (%d chunks)", source, removed)
    else:
        logger.debug("%s: not indexed, nothing to remove", source)
    return removed


def reconcile(
    store: DocumentStore,
    chunker: Chunker,
    docs_dir: Path,
    *,
    stop: threading.Event | None = None,
) -> ReconcileSummary:
    """Bring the index in line with the PDFs on disk (start-up and full re-scan).

    Deletes documents whose file is gone, then indexes new and changed files. A failing file
    is logged and recorded in `failed`; the run continues with the next one. If `stop` is set,
    the run ends after the current file (`interrupted`). Raises `FileNotFoundError` if
    `docs_dir` is missing.
    """
    if not docs_dir.is_dir():
        # Never treat a missing (e.g. unmounted) folder as "all documents deleted".
        raise FileNotFoundError(f"docs dir {docs_dir} does not exist")
    start = time.monotonic()
    summary = ReconcileSummary()
    pdfs = find_pdfs(docs_dir)
    on_disk = {source_from_path(p, docs_dir) for p in pdfs}
    indexed = {doc.source for doc in store.list_documents()}
    logger.info(
        "Reconcile %s: %d PDF(s) on disk, %d document(s) in the index",
        docs_dir,
        len(on_disk),
        len(indexed),
    )

    for source in sorted(indexed - on_disk):
        try:
            remove_file(store, docs_dir, docs_dir / source)
            summary.removed.append(source)
        except Exception as exc:
            logger.exception("%s: removing from index failed", source)
            summary.failed[source] = str(exc)

    for number, path in enumerate(pdfs, start=1):
        if stop is not None and stop.is_set():
            logger.warning("Reconcile interrupted before %s", path.name)
            summary.interrupted = True
            break
        source = source_from_path(path, docs_dir)
        logger.debug("[%d/%d] %s", number, len(pdfs), source)
        try:
            result = index_file(store, chunker, docs_dir, path)
        except PdfExtractionError as exc:
            logger.error("[%d/%d] %s: skipped, %s", number, len(pdfs), source, exc)
            summary.failed[source] = str(exc)
            continue
        except Exception as exc:
            logger.exception("[%d/%d] %s: indexing failed", number, len(pdfs), source)
            summary.failed[source] = str(exc)
            continue
        if result.status == "indexed":
            summary.indexed.append(source)
        else:
            summary.skipped.append(source)

    summary.seconds = time.monotonic() - start
    logger.info(
        "Reconcile done in %.1f s: %d indexed, %d unchanged, %d removed, %d failed%s",
        summary.seconds,
        len(summary.indexed),
        len(summary.skipped),
        len(summary.removed),
        len(summary.failed),
        " (interrupted)" if summary.interrupted else "",
    )
    return summary
