"""`python -m assistant.ingest` entry point with injected Qdrant client and embedder."""

from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from assistant.embeddings import FakeEmbedder
from assistant.ingest import __main__ as cli
from assistant.rag.store import DocumentStore

DIMS = 32
COLLECTION = "test_cli"


@pytest.fixture
def client() -> QdrantClient:
    return QdrantClient(":memory:")


@pytest.fixture
def settings(make_settings, tmp_path: Path):
    return make_settings(docs_dir=tmp_path, qdrant_collection=COLLECTION, chunk_size=200)


def run_cli(argv, settings, client):
    return cli.run(argv, settings=settings, client=client, embedder=FakeEmbedder(DIMS))


def indexed(client: QdrantClient) -> list[str]:
    store = DocumentStore(client, COLLECTION, FakeEmbedder(DIMS))
    return [doc.source for doc in store.list_documents()]


def test_once_indexes_and_exits_zero(settings, client, make_pdf) -> None:
    make_pdf(["First report."], name="a.pdf")
    make_pdf(["Second report."], name="sub/b.pdf")
    assert run_cli(["--once"], settings, client) == cli.EXIT_OK
    assert indexed(client) == ["a.pdf", "sub/b.pdf"]
    # second run: everything unchanged, still fine
    assert run_cli(["--once"], settings, client) == cli.EXIT_OK


def test_once_exit_code_reports_failed_files(settings, client, make_pdf, tmp_path) -> None:
    make_pdf(["Good."], name="good.pdf")
    (tmp_path / "broken.pdf").write_bytes(b"broken")
    assert run_cli(["--once"], settings, client) == cli.EXIT_FILES_FAILED
    assert indexed(client) == ["good.pdf"]


def test_missing_docs_dir(make_settings, client, tmp_path) -> None:
    settings = make_settings(docs_dir=tmp_path / "missing", qdrant_collection=COLLECTION)
    assert run_cli(["--once"], settings, client) == cli.EXIT_SETUP_FAILED


def test_collection_with_wrong_dimension_aborts(settings, client) -> None:
    client.create_collection(
        COLLECTION,
        vectors_config=models.VectorParams(size=DIMS + 1, distance=models.Distance.COSINE),
    )
    assert run_cli(["--once"], settings, client) == cli.EXIT_SETUP_FAILED


def test_without_once_starts_the_watcher(settings, client, monkeypatch) -> None:
    calls = []

    def fake_run_watcher(store, chunker, docs_dir, *, poll_seconds, stop):
        calls.append((store.collection, docs_dir, poll_seconds, stop.is_set()))

    monkeypatch.setattr(cli, "run_watcher", fake_run_watcher)
    assert run_cli([], settings, client) == cli.EXIT_OK
    assert calls == [(COLLECTION, settings.docs_dir, settings.watch_poll_seconds, False)]


class FlakyClient:
    def __init__(self, failures: int) -> None:
        self.failures = failures
        self.calls = 0

    def get_collections(self):
        self.calls += 1
        if self.calls <= self.failures:
            raise ConnectionError("connection refused")
        return []


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def test_wait_for_qdrant_retries_with_backoff() -> None:
    client, clock = FlakyClient(failures=3), FakeClock()
    cli.wait_for_qdrant(client, "http://q", timeout=60, sleep=clock.sleep, clock=clock)
    assert client.calls == 4
    assert clock.sleeps == [1.0, 2.0, 4.0]


def test_wait_for_qdrant_gives_up_after_timeout() -> None:
    client, clock = FlakyClient(failures=10**6), FakeClock()
    with pytest.raises(cli.QdrantUnavailableError, match="not reachable after 30 s"):
        cli.wait_for_qdrant(client, "http://q", timeout=30, sleep=clock.sleep, clock=clock)
    assert clock.now == pytest.approx(30)
    assert max(clock.sleeps) == 10.0


def test_unreachable_qdrant_exits_with_setup_error(settings, monkeypatch) -> None:
    def unavailable(client, url, **kwargs):
        raise cli.QdrantUnavailableError(f"Qdrant at {url} not reachable")

    monkeypatch.setattr(cli, "wait_for_qdrant", unavailable)
    assert run_cli(["--once"], settings, FlakyClient(0)) == cli.EXIT_SETUP_FAILED
