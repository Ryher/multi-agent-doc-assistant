"""DocumentStore against in-memory Qdrant with FakeEmbedder.

FakeEmbedder vectors are hashes, so a query only matches a chunk with exactly the same text.
The test pages are therefore short (one chunk per page) and searched with their exact text.
"""

import pytest
from qdrant_client import QdrantClient, models

from assistant.embeddings import FakeEmbedder
from assistant.rag.chunking import Chunk, Chunker
from assistant.rag.pdf import extract_pages
from assistant.rag.store import (
    CollectionConfigError,
    DocumentStore,
    chunk_id,
    source_from_path,
)

DIMS = 32
COLLECTION = "test_docs"
PAGES_A = [
    "Revenue for fiscal 2022 was 23.6 billion dollars.",
    "",
    "Gross margin improved to 45 percent.",
    "The company employs about 25,000 people.",
]
PAGES_B = ["Capital expenditures were 1.5 billion dollars.", "Dividends were raised again."]


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture
def store(client: QdrantClient) -> DocumentStore:
    s = DocumentStore(client, COLLECTION, FakeEmbedder(DIMS), batch_size=2)
    s.ensure_collection()
    return s


@pytest.fixture
def index_pdf(make_pdf, store: DocumentStore):
    chunker = Chunker(chunk_size=1000, chunk_overlap=150)

    def _index(pages: list[str], source: str, file_hash: str = "hash-1") -> list[Chunk]:
        path = make_pdf(pages, name=source)
        chunks = chunker.split(source, extract_pages(path))
        store.upsert_document(source, file_hash, chunks)
        return chunks

    return _index


def test_ensure_collection_creates_cosine_collection(client, store):
    store.ensure_collection()  # second call is a no-op

    vectors = client.get_collection(COLLECTION).config.params.vectors
    assert vectors.size == DIMS
    assert vectors.distance == models.Distance.COSINE


def test_dimension_mismatch_raises(client, store):
    other = DocumentStore(client, COLLECTION, FakeEmbedder(DIMS * 2))

    with pytest.raises(CollectionConfigError, match="vector size 32"):
        other.ensure_collection()


def test_wrong_distance_raises(client):
    client.create_collection(
        "dot_docs", vectors_config=models.VectorParams(size=DIMS, distance=models.Distance.DOT)
    )

    with pytest.raises(CollectionConfigError, match="Cosine"):
        DocumentStore(client, "dot_docs", FakeEmbedder(DIMS)).ensure_collection()


def test_indexed_pdf_is_found_with_correct_page(store, index_pdf):
    index_pdf(PAGES_A, "reports/a.pdf")
    index_pdf(PAGES_B, "b.pdf")

    hits = store.search("Gross margin improved to 45 percent.", top_k=3)

    assert len(hits) == 3
    assert (hits[0].source, hits[0].page) == ("reports/a.pdf", 3)
    assert hits[0].text == "Gross margin improved to 45 percent."
    assert hits[0].score == pytest.approx(1.0)
    assert hits[0].chunk_id == chunk_id("reports/a.pdf", 1)
    assert hits[0].score > hits[1].score


def test_search_filtered_by_source(store, index_pdf):
    index_pdf(PAGES_A, "a.pdf")
    index_pdf(PAGES_B, "b.pdf")

    hits = store.search("Gross margin improved to 45 percent.", top_k=10, source="b.pdf")

    assert {h.source for h in hits} == {"b.pdf"}
    assert len(hits) == 2


def test_search_rejects_invalid_top_k(store):
    with pytest.raises(ValueError):
        store.search("anything", top_k=0)


def test_reindexing_creates_no_duplicates(store, index_pdf):
    chunks = index_pdf(PAGES_A, "a.pdf")
    assert store.count() == len(chunks) == 3

    index_pdf(PAGES_A, "a.pdf", file_hash="hash-2")

    assert store.count() == 3
    assert store.get_file_hash("a.pdf") == "hash-2"


def test_reindexing_shorter_version_removes_leftover_chunks(store, index_pdf):
    index_pdf(PAGES_A, "a.pdf")
    index_pdf(["Only one page now."], "a.pdf", file_hash="hash-2")

    assert store.count("a.pdf") == 1
    assert store.search("Gross margin improved to 45 percent.", top_k=5)[0].page == 1


def test_delete_removes_only_that_document(store, index_pdf):
    index_pdf(PAGES_A, "a.pdf")
    index_pdf(PAGES_B, "b.pdf")

    deleted = store.delete_document("a.pdf")

    assert deleted == 3
    assert store.count("a.pdf") == 0
    assert store.count("b.pdf") == 2
    assert {h.source for h in store.search("Revenue", top_k=10)} == {"b.pdf"}
    assert store.delete_document("a.pdf") == 0


def test_list_documents(store, index_pdf):
    assert store.list_documents() == []
    index_pdf(PAGES_A, "reports/a.pdf", file_hash="aaa")
    index_pdf(PAGES_B, "b.pdf", file_hash="bbb")

    docs = store.list_documents()

    assert [d.source for d in docs] == ["b.pdf", "reports/a.pdf"]
    b, a = docs
    assert (a.pages, a.chunks, a.file_hash) == (4, 3, "aaa")
    assert (b.pages, b.chunks, b.file_hash) == (2, 2, "bbb")
    assert a.indexed_at.endswith("+00:00")


def test_list_documents_scrolls_past_one_page(store, monkeypatch):
    monkeypatch.setattr("assistant.rag.store._SCROLL_PAGE_SIZE", 2)
    chunks = [Chunk(source="x.pdf", page=i + 1, chunk_index=i, text=f"t{i}") for i in range(5)]
    store.upsert_document("x.pdf", "h", chunks)

    (doc,) = store.list_documents()

    assert (doc.chunks, doc.pages) == (5, 5)


def test_get_file_hash(store, index_pdf):
    assert store.get_file_hash("a.pdf") is None
    index_pdf(PAGES_A, "a.pdf", file_hash="abc123")

    assert store.get_file_hash("a.pdf") == "abc123"


def test_upsert_rejects_chunks_of_other_source(store):
    chunk = Chunk(source="other.pdf", page=1, chunk_index=0, text="x")

    with pytest.raises(ValueError):
        store.upsert_document("a.pdf", "h", [chunk])


def test_chunk_id_is_deterministic_uuid():
    assert chunk_id("a.pdf", 0) == chunk_id("a.pdf", 0)
    assert chunk_id("a.pdf", 0) != chunk_id("a.pdf", 1)
    assert chunk_id("a.pdf", 0) != chunk_id("b.pdf", 0)
    assert len(chunk_id("a.pdf", 0)) == 36


def test_source_from_path_uses_forward_slashes(tmp_path):
    docs = tmp_path / "docs"
    path = docs / "sub" / "report.pdf"

    assert source_from_path(path, docs) == "sub/report.pdf"
