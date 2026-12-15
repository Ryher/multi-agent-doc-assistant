"""Qdrant-backed document store: collection setup, upsert, delete, search and listing.

One point per chunk. Point IDs are `uuid5(CHUNK_ID_NAMESPACE, f"{source}:{chunk_index}")`, so
indexing the same document again overwrites its points instead of duplicating them.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable, Iterator, Sequence
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel
from qdrant_client import QdrantClient, models
from qdrant_client.http.exceptions import UnexpectedResponse

from assistant.embeddings import Embedder
from assistant.rag.chunking import Chunk

# Fixed namespace for chunk IDs; changing it would orphan every indexed point.
CHUNK_ID_NAMESPACE = uuid.UUID("3a0f5d2e-6c1b-5b8e-9f61-2d4c7e9a1b03")

_SCROLL_PAGE_SIZE = 1000
# Placeholder for file_hash/indexed_at while a document is still being written.
_PENDING = ""


class CollectionConfigError(RuntimeError):
    """The existing Qdrant collection does not match the embedding model (size or distance)."""


class SearchHit(BaseModel):
    chunk_id: str
    source: str
    page: int
    text: str
    score: float


class DocumentInfo(BaseModel):
    source: str
    pages: int  # highest page number with indexed text (= page count unless trailing pages empty)
    chunks: int
    indexed_at: str
    file_hash: str


def chunk_id(source: str, chunk_index: int) -> str:
    """Deterministic point ID of a chunk."""
    return str(uuid.uuid5(CHUNK_ID_NAMESPACE, f"{source}:{chunk_index}"))


def source_from_path(path: Path, docs_dir: Path) -> str:
    """`source` of a file: its path relative to the docs dir with forward slashes."""
    return path.resolve().relative_to(docs_dir.resolve()).as_posix()


def _source_filter(source: str) -> models.Filter:
    return models.Filter(
        must=[models.FieldCondition(key="source", match=models.MatchValue(value=source))]
    )


def _batched[T](items: Sequence[T], size: int) -> Iterator[Sequence[T]]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


class DocumentStore:
    """All index access of the application goes through this class."""

    def __init__(
        self,
        client: QdrantClient,
        collection: str,
        embedder: Embedder,
        *,
        batch_size: int = 64,
    ) -> None:
        self.client = client
        self.collection = collection
        self.embedder = embedder
        self.batch_size = batch_size

    # --- collection ---------------------------------------------------------------------------

    def ensure_collection(self) -> None:
        """Create the collection if missing, otherwise check it fits the embedder. Idempotent."""
        if not self.client.collection_exists(self.collection):
            try:
                self.client.create_collection(
                    self.collection,
                    vectors_config=models.VectorParams(
                        size=self.embedder.dimensions, distance=models.Distance.COSINE
                    ),
                )
            except (UnexpectedResponse, ValueError):
                # Another process (ingestor / MCP server) may have created it in the meantime.
                if not self.client.collection_exists(self.collection):
                    raise
        self._check_collection()
        info = self.client.get_collection(self.collection)
        if "source" not in (info.payload_schema or {}):
            self.client.create_payload_index(
                self.collection, "source", field_schema=models.PayloadSchemaType.KEYWORD
            )

    def _check_collection(self) -> None:
        vectors = self.client.get_collection(self.collection).config.params.vectors
        if not isinstance(vectors, models.VectorParams):
            raise CollectionConfigError(
                f"Qdrant collection {self.collection!r} uses named vectors; expected a single "
                "unnamed vector. Delete the collection and re-index."
            )
        if vectors.size != self.embedder.dimensions:
            raise CollectionConfigError(
                f"Qdrant collection {self.collection!r} has vector size {vectors.size}, but the "
                f"embedding model produces {self.embedder.dimensions} dimensions "
                "(EMBEDDING_DIMENSIONS). Changing the model requires deleting the collection "
                "and re-indexing all documents."
            )
        if vectors.distance != models.Distance.COSINE:
            raise CollectionConfigError(
                f"Qdrant collection {self.collection!r} uses {vectors.distance} distance; "
                "expected Cosine. Delete the collection and re-index."
            )

    # --- writing ------------------------------------------------------------------------------

    def upsert_document(
        self,
        source: str,
        file_hash: str,
        chunks: Sequence[Chunk],
        *,
        progress: Callable[[int, int], None] | None = None,
    ) -> int:
        """Index all chunks of one document; replaces a previous version of the same `source`.

        Points are overwritten via their deterministic IDs; leftover chunks of an older, longer
        version (higher `chunk_index`) are deleted afterwards. `file_hash` and `indexed_at` are
        written to all points only at the very end, so an interrupted run never looks like a
        complete index of the new file (`get_file_hash` then differs and triggers re-indexing).
        `progress(done, total)` is called after each embedded batch (for logging long runs).
        Returns the number of chunks.
        """
        if any(chunk.source != source for chunk in chunks):
            raise ValueError(f"all chunks must belong to source {source!r}")

        done = 0
        for batch in _batched(chunks, self.batch_size):
            vectors = self.embedder.embed_documents([chunk.text for chunk in batch])
            points = [
                models.PointStruct(
                    id=chunk_id(source, chunk.chunk_index),
                    vector=vector,
                    payload={
                        "source": source,
                        "page": chunk.page,
                        "chunk_index": chunk.chunk_index,
                        "text": chunk.text,
                        "file_hash": _PENDING,
                        "indexed_at": _PENDING,
                    },
                )
                for chunk, vector in zip(batch, vectors, strict=True)
            ]
            self.client.upsert(self.collection, points=points, wait=True)
            done += len(batch)
            if progress is not None:
                progress(done, len(chunks))

        stale = models.Filter(
            must=[
                models.FieldCondition(key="source", match=models.MatchValue(value=source)),
                models.FieldCondition(key="chunk_index", range=models.Range(gte=len(chunks))),
            ]
        )
        self.client.delete(
            self.collection, points_selector=models.FilterSelector(filter=stale), wait=True
        )
        if chunks:
            self.client.set_payload(
                self.collection,
                payload={
                    "file_hash": file_hash,
                    "indexed_at": datetime.now(UTC).isoformat(timespec="seconds"),
                },
                points=models.FilterSelector(filter=_source_filter(source)),
                wait=True,
            )
        return len(chunks)

    def delete_document(self, source: str) -> int:
        """Delete all chunks of `source`. Returns how many there were."""
        count = self.count(source)
        if count:
            self.client.delete(
                self.collection,
                points_selector=models.FilterSelector(filter=_source_filter(source)),
                wait=True,
            )
        return count

    # --- reading ------------------------------------------------------------------------------

    def count(self, source: str | None = None) -> int:
        """Number of chunks in the collection, optionally only for one `source`."""
        count_filter = _source_filter(source) if source is not None else None
        return self.client.count(self.collection, count_filter=count_filter, exact=True).count

    def search(self, query: str, top_k: int = 5, source: str | None = None) -> list[SearchHit]:
        """Semantic search; optionally restricted to one document."""
        if top_k < 1:
            raise ValueError("top_k must be at least 1")
        response = self.client.query_points(
            self.collection,
            query=self.embedder.embed_query(query),
            query_filter=_source_filter(source) if source is not None else None,
            limit=top_k,
            with_payload=True,
        )
        return [
            SearchHit(
                chunk_id=str(point.id),
                source=point.payload["source"],
                page=point.payload["page"],
                text=point.payload["text"],
                score=point.score,
            )
            for point in response.points
            if point.payload is not None
        ]

    def _scroll(
        self, fields: list[str], scroll_filter: models.Filter | None = None
    ) -> Iterator[models.Record]:
        offset = None
        while True:
            records, offset = self.client.scroll(
                self.collection,
                scroll_filter=scroll_filter,
                limit=_SCROLL_PAGE_SIZE,
                offset=offset,
                with_payload=fields,
                with_vectors=False,
            )
            yield from records
            if offset is None:
                return

    def list_documents(self) -> list[DocumentInfo]:
        """One entry per indexed document, sorted by `source`."""
        docs: dict[str, dict] = {}
        for record in self._scroll(["source", "page", "indexed_at", "file_hash"]):
            payload = record.payload or {}
            entry = docs.setdefault(
                payload["source"],
                {"pages": 0, "chunks": 0, "indexed_at": "", "file_hash": ""},
            )
            entry["chunks"] += 1
            entry["pages"] = max(entry["pages"], payload["page"])
            if payload["indexed_at"] >= entry["indexed_at"]:
                entry["indexed_at"] = payload["indexed_at"]
                entry["file_hash"] = payload["file_hash"]
        return [DocumentInfo(source=source, **docs[source]) for source in sorted(docs)]

    def get_file_hash(self, source: str) -> str | None:
        """Hash stored with the indexed version of `source`.

        None if the document is not indexed, or its last indexing run did not complete.
        """
        records, _ = self.client.scroll(
            self.collection,
            scroll_filter=_source_filter(source),
            limit=1,
            with_payload=["file_hash"],
            with_vectors=False,
        )
        if not records or records[0].payload is None:
            return None
        return records[0].payload.get("file_hash") or None
