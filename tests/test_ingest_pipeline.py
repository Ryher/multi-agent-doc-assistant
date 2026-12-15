"""Ingestion pipeline (hash, index_file, remove_file, reconcile) against in-memory Qdrant."""

import hashlib
import threading
from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from assistant.embeddings import FakeEmbedder
from assistant.ingest import pipeline
from assistant.ingest.pipeline import (
    file_sha256,
    find_pdfs,
    index_file,
    reconcile,
    remove_file,
)
from assistant.rag.chunking import Chunker
from assistant.rag.pdf import PdfExtractionError
from assistant.rag.store import DocumentStore

DIMS = 32


@pytest.fixture
def store() -> DocumentStore:
    s = DocumentStore(QdrantClient(":memory:"), "test_ingest", FakeEmbedder(DIMS), batch_size=2)
    s.ensure_collection()
    return s


@pytest.fixture
def chunker() -> Chunker:
    return Chunker(chunk_size=200, chunk_overlap=20)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    return tmp_path  # make_pdf writes below tmp_path


def sources(store: DocumentStore) -> list[str]:
    return [doc.source for doc in store.list_documents()]


def test_file_sha256_matches_hashlib(tmp_path: Path) -> None:
    path = tmp_path / "data.bin"
    content = b"x" * (3 * 1024 * 1024 + 17)  # spans several read blocks
    path.write_bytes(content)
    assert file_sha256(path) == hashlib.sha256(content).hexdigest()


def test_find_pdfs_is_recursive_and_case_insensitive(docs: Path, make_pdf) -> None:
    make_pdf(["a"], name="a.pdf")
    make_pdf(["b"], name="sub/deeper/B.PDF")
    (docs / "notes.txt").write_text("no pdf")
    (docs / "folder.pdf").mkdir()  # a directory with a .pdf name is not a file
    assert [p.relative_to(docs).as_posix() for p in find_pdfs(docs)] == [
        "a.pdf",
        "sub/deeper/B.PDF",
    ]


def test_index_file_indexes_then_skips_unchanged(store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Revenue grew strongly.", "Margins improved."], name="report.pdf")

    first = index_file(store, chunker, docs, path)
    assert first.status == "indexed"
    assert (first.source, first.pages, first.chunks) == ("report.pdf", 2, 2)
    assert store.get_file_hash("report.pdf") == file_sha256(path)

    second = index_file(store, chunker, docs, path)
    assert second.status == "skipped"
    assert store.count("report.pdf") == 2


def test_index_file_replaces_changed_document(store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Old page one.", "Old page two.", "Old page three."], name="r.pdf")
    index_file(store, chunker, docs, path)

    make_pdf(["New single page."], name="r.pdf")
    result = index_file(store, chunker, docs, path)

    assert result.status == "indexed"
    assert store.count("r.pdf") == 1
    assert store.search("New single page.", top_k=1)[0].text == "New single page."
    assert store.get_file_hash("r.pdf") == file_sha256(path)


def test_index_file_logs_progress_for_long_runs(
    store, chunker, docs, make_pdf, caplog, monkeypatch
) -> None:
    path = make_pdf([f"Page {i} text." for i in range(6)], name="long.pdf")
    caplog.set_level("INFO", logger="assistant.ingest")
    monkeypatch.setattr(pipeline, "PROGRESS_LOG_SECONDS", 0.0)  # log after every batch
    index_file(store, chunker, docs, path)
    messages = [r.getMessage() for r in caplog.records]
    assert any("embedded 2/6 chunks" in m for m in messages)
    assert any("indexed 6 pages / 6 chunks" in m for m in messages)


def test_broken_replacement_removes_old_version(store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Valid content."], name="r.pdf")
    index_file(store, chunker, docs, path)

    path.write_bytes(b"%PDF-1.4 this is not really a pdf")
    with pytest.raises(PdfExtractionError):
        index_file(store, chunker, docs, path)
    assert store.count("r.pdf") == 0


def test_remove_file(store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Some text."], name="gone.pdf")
    index_file(store, chunker, docs, path)
    path.unlink()

    assert remove_file(store, docs, path) == 1
    assert sources(store) == []
    assert remove_file(store, docs, path) == 0  # idempotent


def test_reconcile_new_unchanged_changed_deleted(store, chunker, docs, make_pdf) -> None:
    keep = make_pdf(["Unchanged document."], name="keep.pdf")
    change = make_pdf(["Version one."], name="change.pdf")
    delete = make_pdf(["To be deleted."], name="delete.pdf")
    first = reconcile(store, chunker, docs)
    assert sorted(first.indexed) == ["change.pdf", "delete.pdf", "keep.pdf"]
    assert first.ok

    make_pdf(["Version two, longer.", "With a second page."], name="change.pdf")
    delete.unlink()
    make_pdf(["Brand new file."], name="new.pdf")
    second = reconcile(store, chunker, docs)

    assert sorted(second.indexed) == ["change.pdf", "new.pdf"]
    assert second.skipped == ["keep.pdf"]
    assert second.removed == ["delete.pdf"]
    assert second.failed == {}
    assert sources(store) == ["change.pdf", "keep.pdf", "new.pdf"]
    assert store.count("change.pdf") == 2
    assert store.get_file_hash("change.pdf") == file_sha256(change)
    assert store.get_file_hash("keep.pdf") == file_sha256(keep)


def test_reconcile_skips_broken_pdf_and_indexes_the_rest(store, chunker, docs, make_pdf) -> None:
    make_pdf(["Good one."], name="a_good.pdf")
    (docs / "b_broken.pdf").write_bytes(b"garbage, not a pdf")
    make_pdf([""], name="c_empty.pdf")  # no extractable text
    make_pdf(["Good two."], name="d_good.pdf")

    summary = reconcile(store, chunker, docs)

    assert summary.indexed == ["a_good.pdf", "d_good.pdf"]
    assert sorted(summary.failed) == ["b_broken.pdf", "c_empty.pdf"]
    assert not summary.ok
    assert sources(store) == ["a_good.pdf", "d_good.pdf"]


def test_reconcile_continues_after_unexpected_error(
    store, chunker, docs, make_pdf, monkeypatch
) -> None:
    make_pdf(["First."], name="a.pdf")
    make_pdf(["Second."], name="b.pdf")
    original = store.upsert_document

    def flaky(source, file_hash, chunks, **kwargs):
        if source == "a.pdf":
            raise RuntimeError("qdrant hiccup")
        return original(source, file_hash, chunks, **kwargs)

    monkeypatch.setattr(store, "upsert_document", flaky)
    summary = reconcile(store, chunker, docs)
    assert summary.failed == {"a.pdf": "qdrant hiccup"}
    assert summary.indexed == ["b.pdf"]


def test_reconcile_subfolders_use_forward_slashes(store, chunker, docs, make_pdf) -> None:
    make_pdf(["Nested report."], name="2023/q4/Report.PDF")
    summary = reconcile(store, chunker, docs)
    assert summary.indexed == ["2023/q4/Report.PDF"]
    assert sources(store) == ["2023/q4/Report.PDF"]


def test_reconcile_stops_between_files(store, chunker, docs, make_pdf) -> None:
    make_pdf(["One."], name="a.pdf")
    make_pdf(["Two."], name="b.pdf")
    stop = threading.Event()
    stop.set()
    summary = reconcile(store, chunker, docs, stop=stop)
    assert summary.interrupted
    assert not summary.ok
    assert sources(store) == []


def test_reconcile_refuses_missing_docs_dir(store, chunker, docs, make_pdf) -> None:
    index_file(store, chunker, docs, make_pdf(["Keep me."], name="a.pdf"))
    with pytest.raises(FileNotFoundError):
        reconcile(store, chunker, docs / "not-mounted")
    assert sources(store) == ["a.pdf"]  # nothing deleted
