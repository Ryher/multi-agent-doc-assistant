"""Run the MCP server: ``python -m assistant.mcp_server [--host H] [--port P]``.

Connects to Qdrant (waiting up to ~60 s for it to come up), makes sure the collection exists
and fits the embedding model, loads the embedding model once, then serves Streamable HTTP at
``http://<host>:<port>/mcp`` (health check: ``GET /health``).
"""

from __future__ import annotations

import argparse
import logging
import time

from qdrant_client import QdrantClient

from assistant.config import get_settings
from assistant.embeddings import get_embedder
from assistant.logging import setup_logging
from assistant.mcp_server.server import DEFAULT_HOST, DEFAULT_PORT, MCP_PATH, create_server
from assistant.rag.store import CollectionConfigError, DocumentStore

logger = logging.getLogger("assistant.mcp_server")

QDRANT_WAIT_SECONDS = 60.0
QDRANT_TIMEOUT_SECONDS = 10


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Serve the document search tools over MCP.")
    parser.add_argument(
        "--host", default=DEFAULT_HOST, help=f"bind address (default {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})"
    )
    return parser.parse_args(argv)


def wait_for_collection(store: DocumentStore, timeout: float = QDRANT_WAIT_SECONDS) -> None:
    """`ensure_collection()`, retried with backoff while Qdrant is not reachable yet.

    A collection that does not fit the embedding model (`CollectionConfigError`) is not retried.
    """
    deadline = time.monotonic() + timeout
    delay = 1.0
    while True:
        try:
            store.ensure_collection()
            return
        except CollectionConfigError:
            raise
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(f"Qdrant not reachable after {timeout:.0f} s: {exc}") from exc
            logger.info("Waiting for Qdrant (%s); retrying in %.0f s", exc, min(delay, remaining))
            time.sleep(min(delay, remaining))
            delay = min(delay * 2, 10.0)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    settings = get_settings()
    setup_logging(settings.log_level)

    client = QdrantClient(url=settings.qdrant_url, timeout=QDRANT_TIMEOUT_SECONDS)
    embedder = get_embedder(settings)
    store = DocumentStore(client, settings.qdrant_collection, embedder)

    logger.info("Connecting to Qdrant at %s", settings.qdrant_url)
    wait_for_collection(store)

    # Load (and on first start download) the model now, not on the first user query.
    started = time.perf_counter()
    embedder.embed_query("warm-up")
    logger.info(
        "Embedding model %s ready (%.1f s)", settings.embedding_model, time.perf_counter() - started
    )

    server = create_server(store, settings, host=args.host, port=args.port)
    logger.info("Serving MCP (Streamable HTTP) on http://%s:%d%s", args.host, args.port, MCP_PATH)
    server.run("streamable-http")


if __name__ == "__main__":
    main()
