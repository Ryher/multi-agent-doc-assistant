import math

import pytest

from assistant.embeddings import (
    Embedder,
    EmbeddingDimensionError,
    FakeEmbedder,
    FastEmbedEmbedder,
    get_embedder,
)


def _norm(vector: list[float]) -> float:
    return math.sqrt(sum(v * v for v in vector))


@pytest.mark.parametrize("dimensions", [8, 384, 768, 1000])
def test_fake_embedder_dimension_and_norm(dimensions: int):
    embedder = FakeEmbedder(dimensions)

    vector = embedder.embed_query("What was the revenue in 2022?")

    assert len(vector) == dimensions
    assert _norm(vector) == pytest.approx(1.0)


def test_fake_embedder_is_deterministic():
    a, b = FakeEmbedder(64), FakeEmbedder(64)

    assert a.embed_query("same text") == b.embed_query("same text")
    assert a.embed_documents(["same text"]) == [a.embed_query("same text")]
    assert a.embed_query("same text") != a.embed_query("other text")


def test_fake_embedder_documents():
    embedder = FakeEmbedder(16)

    vectors = embedder.embed_documents(["one", "two", "three"])

    assert len(vectors) == 3
    assert all(len(v) == 16 for v in vectors)
    assert embedder.embed_documents([]) == []


def test_implementations_satisfy_protocol(make_settings):
    assert isinstance(FakeEmbedder(4), Embedder)
    assert isinstance(get_embedder(make_settings()), Embedder)


def test_fastembed_construction_does_not_load_model(tmp_path):
    embedder = FastEmbedEmbedder("BAAI/bge-base-en-v1.5", cache_dir=tmp_path, dimensions=768)

    assert embedder._model is None
    assert embedder.dimensions == 768
    assert list(tmp_path.iterdir()) == []  # nothing downloaded


def test_get_embedder_uses_settings(make_settings, tmp_path):
    settings = make_settings(
        embedding_model="BAAI/bge-small-en-v1.5",
        embedding_dimensions=384,
        embedding_cache_dir=tmp_path,
    )

    embedder = get_embedder(settings)

    assert isinstance(embedder, FastEmbedEmbedder)
    assert embedder.model_name == "BAAI/bge-small-en-v1.5"
    assert embedder.dimensions == 384
    assert embedder.cache_dir == tmp_path
    assert embedder._model is None


def test_bge_query_instruction_is_applied_only_to_queries(tmp_path):
    class StubModel:
        def __init__(self):
            self.queries: list[str] = []
            self.passages: list[str] = []

        def query_embed(self, query, **kwargs):
            self.queries.append(query)
            yield [1.0, 0.0, 0.0]

        def passage_embed(self, texts, **kwargs):
            self.passages.extend(texts)
            for _ in texts:
                yield [0.0, 1.0, 0.0]

    embedder = FastEmbedEmbedder("BAAI/bge-base-en-v1.5", cache_dir=tmp_path, dimensions=3)
    stub = StubModel()
    embedder._model = stub

    assert embedder.embed_query("revenue 2022") == [1.0, 0.0, 0.0]
    assert embedder.embed_documents(["chunk"]) == [[0.0, 1.0, 0.0]]
    assert stub.queries == ["Represent this sentence for searching relevant passages: revenue 2022"]
    assert stub.passages == ["chunk"]


def test_dimension_mismatch_raises(tmp_path):
    class StubModel:
        def passage_embed(self, texts, **kwargs):
            for _ in texts:
                yield [0.0] * 5

    embedder = FastEmbedEmbedder("some/model", cache_dir=tmp_path, dimensions=768)
    embedder._model = StubModel()

    with pytest.raises(EmbeddingDimensionError, match="768"):
        embedder.embed_documents(["chunk"])
