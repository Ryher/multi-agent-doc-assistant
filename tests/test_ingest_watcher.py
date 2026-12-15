"""Watcher: debounce logic and event handling, driven directly (no real filesystem polling)."""

import threading
import time
from pathlib import Path

import pytest
from qdrant_client import QdrantClient
from watchdog.events import (
    DirCreatedEvent,
    DirDeletedEvent,
    DirModifiedEvent,
    DirMovedEvent,
    FileCreatedEvent,
    FileDeletedEvent,
    FileModifiedEvent,
    FileMovedEvent,
)

from assistant.embeddings import FakeEmbedder
from assistant.ingest import watcher
from assistant.ingest.pipeline import index_file
from assistant.ingest.watcher import (
    IngestWorker,
    PdfEventHandler,
    StabilityTracker,
    stat_probe,
)
from assistant.rag.chunking import Chunker
from assistant.rag.store import DocumentStore

DIMS = 32


class FakeFiles:
    """Injectable probe: file states are set by the test instead of the filesystem."""

    def __init__(self) -> None:
        self.states: dict[Path, tuple[int, int]] = {}
        self.calls = 0

    def set(self, path: Path, size: int, mtime: int = 0) -> None:
        self.states[path] = (size, mtime)

    def remove(self, path: Path) -> None:
        self.states.pop(path, None)

    def __call__(self, path: Path) -> tuple[int, int] | None:
        self.calls += 1
        return self.states.get(path)


@pytest.fixture
def store() -> DocumentStore:
    s = DocumentStore(QdrantClient(":memory:"), "test_watch", FakeEmbedder(DIMS), batch_size=4)
    s.ensure_collection()
    return s


@pytest.fixture
def chunker() -> Chunker:
    return Chunker(chunk_size=200, chunk_overlap=20)


@pytest.fixture
def docs(tmp_path: Path) -> Path:
    return tmp_path


@pytest.fixture
def worker(store, chunker, docs) -> IngestWorker:
    # check_interval=0: tests call check_stable() directly, without waiting.
    return IngestWorker(store, chunker, docs, check_interval=0.0)


@pytest.fixture
def handler(worker) -> PdfEventHandler:
    return PdfEventHandler(worker)


def sources(store: DocumentStore) -> list[str]:
    return [doc.source for doc in store.list_documents()]


# --- StabilityTracker ---------------------------------------------------------------------------


def test_tracker_waits_until_size_is_stable() -> None:
    files = FakeFiles()
    path = Path("big.pdf")
    tracker = StabilityTracker(files)

    files.set(path, 100)
    tracker.touch(path)
    files.set(path, 500)  # copy still running
    assert tracker.check() == []
    files.set(path, 900)
    assert tracker.check() == []
    assert tracker.check() == [path]  # unchanged across two checks
    assert tracker.pending == []
    assert tracker.check() == []  # reported only once


def test_tracker_mtime_change_with_same_size_is_not_stable() -> None:
    files = FakeFiles()
    path = Path("prealloc.pdf")
    tracker = StabilityTracker(files)
    files.set(path, 1000, mtime=1)
    tracker.touch(path)
    files.set(path, 1000, mtime=2)  # pre-allocated file still being written
    assert tracker.check() == []
    assert tracker.check() == [path]


def test_tracker_touch_restarts_observation() -> None:
    files = FakeFiles()
    path = Path("a.pdf")
    tracker = StabilityTracker(files)
    files.set(path, 10)
    tracker.touch(path)
    files.set(path, 20)
    tracker.touch(path)  # new modified event
    assert tracker.check() == [path]


def test_tracker_forgets_vanished_files() -> None:
    files = FakeFiles()
    path = Path("tmp.pdf")
    tracker = StabilityTracker(files)
    files.set(path, 10)
    tracker.touch(path)
    files.remove(path)
    assert tracker.check() == []
    assert tracker.pending == []


def test_tracker_handles_multiple_files_independently() -> None:
    files = FakeFiles()
    a, b = Path("a.pdf"), Path("b.pdf")
    tracker = StabilityTracker(files)
    files.set(a, 1)
    files.set(b, 1)
    tracker.touch(a)
    tracker.touch(b)
    files.set(b, 2)
    assert tracker.check() == [a]
    assert tracker.check() == [b]


class FakeClock:
    def __init__(self) -> None:
        self.now = 0.0

    def __call__(self) -> float:
        return self.now


def test_tracker_requires_min_interval_between_observations() -> None:
    files, clock = FakeFiles(), FakeClock()
    path = Path("a.pdf")
    tracker = StabilityTracker(files, min_interval=5.0, clock=clock)
    files.set(path, 10)
    tracker.touch(path)

    clock.now = 4.9
    probes = files.calls
    assert tracker.check() == []  # too early: not even probed
    assert files.calls == probes
    clock.now = 5.0
    assert tracker.check() == [path]


def test_tracker_change_restarts_the_interval() -> None:
    files, clock = FakeFiles(), FakeClock()
    path = Path("a.pdf")
    tracker = StabilityTracker(files, min_interval=5.0, clock=clock)
    files.set(path, 10)
    tracker.touch(path)
    clock.now = 5.0
    files.set(path, 20)
    assert tracker.check() == []  # changed at t=5
    clock.now = 9.0
    assert tracker.check() == []  # unchanged, but only 4 s since the last observation
    clock.now = 10.0
    assert tracker.check() == [path]


def test_stat_probe(tmp_path: Path) -> None:
    path = tmp_path / "x.pdf"
    path.write_bytes(b"12345")
    size, mtime = stat_probe(path)
    assert size == 5 and mtime > 0
    assert stat_probe(tmp_path / "missing.pdf") is None
    assert stat_probe(tmp_path) is None  # directories are not files


# --- event handling ------------------------------------------------------------------------------


def test_created_pdf_is_indexed_after_stability_check(worker, handler, store, make_pdf) -> None:
    path = make_pdf(["Fresh report."], name="new.pdf")
    handler.on_created(FileCreatedEvent(str(path)))
    assert sources(store) == []  # events only queue work

    assert worker.process_events() == 1
    assert worker.check_stable() == [path]
    assert sources(store) == ["new.pdf"]


def test_file_still_growing_is_not_indexed_yet(store, chunker, docs, make_pdf) -> None:
    files = FakeFiles()
    worker = IngestWorker(store, chunker, docs, check_interval=0.0, probe=files)
    handler = PdfEventHandler(worker)
    path = make_pdf(["Content."], name="copying.pdf")

    files.set(path, 10)
    handler.on_created(FileCreatedEvent(str(path)))
    worker.process_events()
    files.set(path, 20)
    assert worker.check_stable() == []
    assert sources(store) == []
    assert worker.check_stable() == [path]
    assert sources(store) == ["copying.pdf"]


def test_modified_pdf_is_reindexed(worker, handler, store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Version one."], name="r.pdf")
    index_file(store, chunker, docs, path)

    make_pdf(["Version two.", "Now with two pages."], name="r.pdf")
    handler.on_modified(FileModifiedEvent(str(path)))
    worker.process_events()
    worker.check_stable()
    assert store.count("r.pdf") == 2


def test_deleted_pdf_is_removed(worker, handler, store, chunker, docs, make_pdf) -> None:
    path = make_pdf(["Soon gone."], name="sub/old.pdf")
    index_file(store, chunker, docs, path)
    path.unlink()

    handler.on_deleted(FileDeletedEvent(str(path)))
    worker.process_events()
    assert sources(store) == []


def test_delete_cancels_pending_index(worker, handler, store, make_pdf) -> None:
    path = make_pdf(["Short-lived."], name="tmp.pdf")
    handler.on_created(FileCreatedEvent(str(path)))
    path.unlink()
    handler.on_deleted(FileDeletedEvent(str(path)))
    worker.process_events()
    assert worker.tracker.pending == []
    assert worker.check_stable() == []


def test_moved_pdf_is_removed_and_reindexed(
    worker, handler, store, chunker, docs, make_pdf
) -> None:
    src = make_pdf(["Renamed report."], name="old_name.pdf")
    index_file(store, chunker, docs, src)
    dest = docs / "archive" / "new_name.pdf"
    dest.parent.mkdir()
    src.rename(dest)

    handler.on_moved(FileMovedEvent(str(src), str(dest)))
    worker.process_events()
    assert sources(store) == []
    worker.check_stable()
    assert sources(store) == ["archive/new_name.pdf"]


def test_rename_from_temp_name_to_pdf_is_indexed(worker, handler, store, docs, make_pdf) -> None:
    final = make_pdf(["Downloaded."], name="report.pdf")
    handler.on_moved(FileMovedEvent(str(docs / "report.pdf.part"), str(final)))
    assert worker.process_events() == 1  # only the "changed" task for the .pdf
    worker.check_stable()
    assert sources(store) == ["report.pdf"]


def test_rename_away_from_pdf_removes(worker, handler, store, chunker, docs, make_pdf) -> None:
    src = make_pdf(["Hidden later."], name="r.pdf")
    index_file(store, chunker, docs, src)
    dest = docs / "r.pdf.bak"
    src.rename(dest)
    handler.on_moved(FileMovedEvent(str(src), str(dest)))
    assert worker.process_events() == 1
    assert sources(store) == []


def test_non_pdf_and_directory_events_are_ignored(worker, handler, docs) -> None:
    handler.on_created(FileCreatedEvent(str(docs / "notes.txt")))
    handler.on_modified(FileModifiedEvent(str(docs / "image.png")))
    handler.on_deleted(FileDeletedEvent(str(docs / "notes.txt")))
    handler.on_created(DirCreatedEvent(str(docs / "folder.pdf")))
    handler.on_modified(DirModifiedEvent(str(docs / "folder.pdf")))
    assert worker.process_events() == 0


def test_uppercase_extension_is_accepted(worker, handler, store, make_pdf) -> None:
    path = make_pdf(["Upper case."], name="REPORT.PDF")
    handler.on_created(FileCreatedEvent(str(path)))
    worker.process_events()
    worker.check_stable()
    assert sources(store) == ["REPORT.PDF"]


def test_directory_delete_or_move_triggers_rescan(
    worker, handler, store, chunker, docs, make_pdf
) -> None:
    a = make_pdf(["In folder."], name="folder/a.pdf")
    index_file(store, chunker, docs, a)
    a.unlink()
    a.parent.rmdir()
    handler.on_deleted(DirDeletedEvent(str(docs / "folder")))
    worker.process_events()
    assert sources(store) == []

    b = make_pdf(["Moved folder."], name="new_folder/b.pdf")
    handler.on_moved(DirMovedEvent(str(docs / "old_folder"), str(b.parent)))
    worker.process_events()
    assert sources(store) == ["new_folder/b.pdf"]


def test_broken_pdf_does_not_stop_the_worker(worker, handler, store, docs, make_pdf) -> None:
    broken = docs / "broken.pdf"
    broken.write_bytes(b"not a pdf at all")
    good = make_pdf(["Still fine."], name="good.pdf")
    handler.on_created(FileCreatedEvent(str(broken)))
    handler.on_created(FileCreatedEvent(str(good)))
    worker.process_events()

    assert worker.check_stable() == [broken, good]
    assert sources(store) == ["good.pdf"]


def test_unexpected_error_does_not_stop_the_worker(
    worker, handler, store, make_pdf, monkeypatch
) -> None:
    a = make_pdf(["A."], name="a.pdf")
    b = make_pdf(["B."], name="b.pdf")
    original = watcher.index_file

    def flaky(store_, chunker_, docs_dir, path):
        if path == a:
            raise RuntimeError("qdrant down")
        return original(store_, chunker_, docs_dir, path)

    monkeypatch.setattr(watcher, "index_file", flaky)
    handler.on_created(FileCreatedEvent(str(a)))
    handler.on_created(FileCreatedEvent(str(b)))
    worker.process_events()
    worker.check_stable()
    assert sources(store) == ["b.pdf"]


def test_locked_file_is_retried(worker, handler, store, make_pdf, monkeypatch) -> None:
    path = make_pdf(["Locked for a while."], name="locked.pdf")
    original = watcher.index_file
    attempts = []

    def locked_once(store_, chunker_, docs_dir, p):
        attempts.append(p)
        if len(attempts) == 1:
            raise PermissionError("used by another process")
        return original(store_, chunker_, docs_dir, p)

    monkeypatch.setattr(watcher, "index_file", locked_once)
    handler.on_created(FileCreatedEvent(str(path)))
    worker.process_events()
    worker.check_stable()
    assert sources(store) == []
    assert worker.tracker.pending == [path]
    worker.check_stable()
    assert sources(store) == ["locked.pdf"]


def test_locked_file_gives_up_after_max_retries(worker, handler, make_pdf, monkeypatch) -> None:
    path = make_pdf(["Always locked."], name="locked.pdf")

    def always_locked(*_args):
        raise PermissionError("used by another process")

    monkeypatch.setattr(watcher, "index_file", always_locked)
    handler.on_created(FileCreatedEvent(str(path)))
    worker.process_events()
    for _ in range(watcher.MAX_LOCKED_RETRIES + 1):
        worker.check_stable()
    assert worker.tracker.pending == []


# --- run loop -----------------------------------------------------------------------------------


def test_run_loop_processes_events_and_stops(store, chunker, docs, make_pdf) -> None:
    worker = IngestWorker(store, chunker, docs, check_interval=0.05)
    stop = threading.Event()
    thread = threading.Thread(target=worker.run, args=(stop,), daemon=True)
    thread.start()
    try:
        worker.file_changed(make_pdf(["Loop test."], name="loop.pdf"))
        deadline = time.monotonic() + 10
        while sources(store) != ["loop.pdf"] and time.monotonic() < deadline:
            time.sleep(0.02)
        assert sources(store) == ["loop.pdf"]
    finally:
        stop.set()
        thread.join(timeout=5)
    assert not thread.is_alive()


def test_stop_handlers_set_event_then_abort_and_restore() -> None:
    import signal

    before = signal.getsignal(signal.SIGTERM)
    stop = threading.Event()
    restore = watcher.install_stop_handlers(stop)
    try:
        handler = signal.getsignal(signal.SIGTERM)
        assert handler is signal.getsignal(signal.SIGINT)
        handler(signal.SIGTERM, None)
        assert stop.is_set()
        with pytest.raises(KeyboardInterrupt):
            handler(signal.SIGTERM, None)  # second signal aborts
    finally:
        restore()
    assert signal.getsignal(signal.SIGTERM) is before
