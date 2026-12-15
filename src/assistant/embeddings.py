"""Text embeddings: a small `Embedder` protocol, the fastembed implementation and a fake for tests.

Documents and queries must always be embedded with the same model.
"""

from __future__ import annotations

import hashlib
import math
import threading
from collections.abc import Iterable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

if TYPE_CHECKING:
    from fastembed import TextEmbedding

    from assistant.config import Settings

# Query instructions recommended by BAAI for retrieval with English BGE models
# (short query -> longer passage). fastembed's `query_embed` does not add them itself.
_BGE_EN_QUERY_INSTRUCTION = "Represent this sentence for searching relevant passages: "
_QUERY_INSTRUCTIONS = {
    "BAAI/bge-small-en-v1.5": _BGE_EN_QUERY_INSTRUCTION,
    "BAAI/bge-base-en-v1.5": _BGE_EN_QUERY_INSTRUCTION,
    "BAAI/bge-large-en-v1.5": _BGE_EN_QUERY_INSTRUCTION,
}


class EmbeddingDimensionError(RuntimeError):
    """Raised when the model produces vectors of a different size than configured."""


@runtime_checkable
class Embedder(Protocol):
    """Anything that turns texts into fixed-size vectors."""

    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        """Embed passages/chunks for indexing."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a search query."""
        ...


class FastEmbedEmbedder:
    """Local ONNX embeddings via fastembed. The model is downloaded/loaded on first use."""

    def __init__(
        self,
        model_name: str,
        cache_dir: str | Path | None,
        dimensions: int,
        *,
        query_instruction: str | None = None,
        batch_size: int = 32,
    ) -> None:
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir is not None else None
        self.dimensions = dimensions
        self.batch_size = batch_size
        self.query_instruction = (
            query_instruction
            if query_instruction is not None
            else _QUERY_INSTRUCTIONS.get(model_name, "")
        )
        self._model: TextEmbedding | None = None
        self._lock = threading.Lock()

    def _get_model(self) -> TextEmbedding:
        if self._model is None:
            with self._lock:
                if self._model is None:
                    # Imported lazily: keeps module import cheap and avoids onnxruntime in tests.
                    from fastembed import TextEmbedding

                    self._model = TextEmbedding(
                        model_name=self.model_name,
                        cache_dir=str(self.cache_dir) if self.cache_dir is not None else None,
                    )
        return self._model

    def _to_lists(self, vectors: Iterable[Any]) -> list[list[float]]:
        result = [[float(x) for x in vector] for vector in vectors]
        for vector in result:
            if len(vector) != self.dimensions:
                raise EmbeddingDimensionError(
                    f"Embedding model {self.model_name!r} produced {len(vector)}-dimensional "
                    f"vectors, but EMBEDDING_DIMENSIONS is {self.dimensions}."
                )
        return result

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        if not texts:
            return []
        model = self._get_model()
        return self._to_lists(model.passage_embed(texts, batch_size=self.batch_size))

    def embed_query(self, text: str) -> list[float]:
        model = self._get_model()
        return self._to_lists(model.query_embed(self.query_instruction + text))[0]


class FakeEmbedder:
    """Deterministic, normalized pseudo-embeddings derived from a hash of the text (tests only)."""

    def __init__(self, dimensions: int = 768) -> None:
        self.dimensions = dimensions

    def _embed(self, text: str) -> list[float]:
        values: list[float] = []
        counter = 0
        while len(values) < self.dimensions:
            digest = hashlib.sha256(f"{counter}:{text}".encode()).digest()
            # Map each 4-byte block to [-1, 1).
            for i in range(0, len(digest), 4):
                block = int.from_bytes(digest[i : i + 4], "big")
                values.append(block / 2**31 - 1.0)
            counter += 1
        values = values[: self.dimensions]
        norm = math.sqrt(sum(v * v for v in values)) or 1.0
        return [v / norm for v in values]

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)


def get_embedder(settings: Settings) -> Embedder:
    """Build the configured embedder (the model itself is loaded lazily)."""
    return FastEmbedEmbedder(
        model_name=settings.embedding_model,
        cache_dir=settings.embedding_cache_dir,
        dimensions=settings.embedding_dimensions,
    )
