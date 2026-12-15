"""Entry point: `python -m assistant.ingest [--once]`.

Without `--once`: reconcile the docs dir with the index, then watch it until Ctrl+C/SIGTERM.
With `--once`: reconcile only; the exit code is 1 if any file failed.
"""

from __future__ import annotations

import argparse
import logging
import threading
import time
from collections.abc import Callable

from qdrant_client import QdrantClient

from assistant.config import Settings, get_settings
from assistant.embeddings import Embedder, get_embedder
from assistant.ingest.pipeline import reconcile
from assistant.ingest.watcher import install_stop_handlers, run_watcher
from assistant.logging import setup_logging
from assistant.rag.chunking import Chunker
from assistant.rag.store import CollectionConfigError, DocumentStore

logger = logging.getLogger("assistant.ingest")

QDRANT_WAIT_SECONDS = 60.0

EXIT_OK = 0
EXIT_FILES_FAILED = 1
EXIT_SETUP_FAILED = 2


class QdrantUnavailableError(RuntimeError):
    """Qdrant did not answer within the start-up timeout."""


def wait_for_qdrant(
    client: QdrantClient,
    url: str,
    *,
    timeout: float = QDRANT_WAIT_SECONDS,
    sleep: Callable[[float], None] = time.sleep,
    clock: Callable[[], float] = time.monotonic,
) -> None:
    """Block until Qdrant answers (in Docker it may start after the ingestor), with backoff."""
    deadline = clock() + timeout
    delay = 1.0
    while True:
        try:
            client.get_collections()
            return
        except Exception as exc:
            remaining = deadline - clock()
            if remaining <= 0:
                raise QdrantUnavailableError(
                    f"Qdrant at {url} not reachable after {timeout:.0f} s: {exc}"
                ) from exc
            wait = min(delay, remaining)
            logger.warning(
                "Qdrant at %s not reachable yet (%s), retrying in %.0f s", url, exc, wait
            )
            sleep(wait)
            delay = min(delay * 2, 10.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m assistant.ingest",
        description="Index the PDFs in DOCS_DIR into Qdrant and keep watching the folder.",
    )
    parser.add_argument(
        "--once",
        action="store_true",
        help="reconcile once and exit (exit code 1 if a file failed)",
    )
    return parser


def run(
    argv: list[str] | None = None,
    *,
    settings: Settings,
    client: QdrantClient | None = None,
    embedder: Embedder | None = None,
    stop: threading.Event | None = None,
) -> int:
    """The ingestor without process setup (logging); dependencies can be injected for tests."""
    args = build_parser().parse_args(argv)
    docs_dir = settings.docs_dir
    if not docs_dir.is_dir():
        logger.error("DOCS_DIR %s does not exist or is not a directory", docs_dir)
        return EXIT_SETUP_FAILED

    if client is None:
        client = QdrantClient(url=settings.qdrant_url, check_compatibility=False)
    embedder = embedder or get_embedder(settings)
    store = DocumentStore(client, settings.qdrant_collection, embedder)
    try:
        wait_for_qdrant(client, settings.qdrant_url)
        store.ensure_collection()
    except (QdrantUnavailableError, CollectionConfigError) as exc:
        logger.error("%s", exc)
        return EXIT_SETUP_FAILED
    chunker = Chunker.from_settings(settings)
    logger.info(
        "Ingestor ready: docs %s, Qdrant %s, collection %r, model %s",
        docs_dir,
        settings.qdrant_url,
        settings.qdrant_collection,
        settings.embedding_model,
    )

    stop = stop or threading.Event()
    restore_signals = install_stop_handlers(stop)
    try:
        if args.once:
            summary = reconcile(store, chunker, docs_dir, stop=stop)
            if summary.failed:
                logger.error("Failed: %s", ", ".join(sorted(summary.failed)))
            return EXIT_OK if summary.ok else EXIT_FILES_FAILED
        run_watcher(store, chunker, docs_dir, poll_seconds=settings.watch_poll_seconds, stop=stop)
        return EXIT_OK
    finally:
        restore_signals()


def main(argv: list[str] | None = None) -> int:
    settings = get_settings()
    setup_logging(settings.log_level)
    # One INFO line per HTTP request to Qdrant would drown the progress output.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    try:
        return run(argv, settings=settings)
    except KeyboardInterrupt:
        logger.warning("Aborted")
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
