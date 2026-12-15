"""Folder watcher: polls the docs dir and keeps the index in sync with the PDFs in it.

Threads: watchdog's `PollingObserver` detects changes and calls `PdfEventHandler`, which only
puts events into the worker's queue. `IngestWorker.run` (on the calling thread) handles them one
after another, so the store is never written concurrently.

Debouncing: a created/modified file is indexed only once its size and mtime are unchanged
between two checks at least `check_interval` apart (`StabilityTracker`), i.e. once a copy has
finished. A new change event restarts the wait.
"""

from __future__ import annotations

import logging
import os
import queue
import signal
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

from watchdog.events import (
    DirDeletedEvent,
    DirMovedEvent,
    FileSystemEvent,
    FileSystemEventHandler,
)
from watchdog.observers.polling import PollingObserver

from assistant.ingest.pipeline import index_file, is_pdf, reconcile, remove_file
from assistant.rag.chunking import Chunker
from assistant.rag.pdf import PdfExtractionError
from assistant.rag.store import DocumentStore

logger = logging.getLogger(__name__)

# (size, mtime_ns) of a file, or None if it does not exist (any more).
FileState = tuple[int, int]
Probe = Callable[[Path], FileState | None]
Clock = Callable[[], float]

# A file that is still locked (e.g. by the copying program on Windows) is retried this often.
MAX_LOCKED_RETRIES = 5


def stat_probe(path: Path) -> FileState | None:
    """Size and modification time of a file; None if it is missing or not a regular file."""
    try:
        st = path.stat()
    except OSError:
        return None
    if not path.is_file():
        return None
    return st.st_size, st.st_mtime_ns


class StabilityTracker:
    """Remembers changed files until their size/mtime is the same at two consecutive checks.

    Two observations must be at least `min_interval` seconds apart, so a file is never taken
    as complete just because two probes happened in quick succession.
    """

    def __init__(
        self, probe: Probe = stat_probe, *, min_interval: float = 0.0, clock: Clock = time.monotonic
    ) -> None:
        self.probe = probe
        self.min_interval = min_interval
        self.clock = clock
        # path -> (last observed state, time of that observation)
        self._last: dict[Path, tuple[FileState | None, float]] = {}

    def touch(self, path: Path) -> None:
        """A change was seen: (re)start observing the file from its current state."""
        self._last[path] = (self.probe(path), self.clock())

    def discard(self, path: Path) -> None:
        self._last.pop(path, None)

    @property
    def pending(self) -> list[Path]:
        return sorted(self._last)

    def check(self) -> list[Path]:
        """Probe pending files observed at least `min_interval` ago; return (and forget) those
        whose state did not change since that observation."""
        ready: list[Path] = []
        for path, (previous, observed_at) in list(self._last.items()):
            now = self.clock()
            if now - observed_at < self.min_interval:
                continue
            current = self.probe(path)
            if current is None:
                # Gone (deleted/moved away): the delete/move event takes care of the index.
                del self._last[path]
            elif current == previous:
                del self._last[path]
                ready.append(path)
            else:
                self._last[path] = (current, now)
        return sorted(ready)


@dataclass(frozen=True)
class _Task:
    kind: Literal["changed", "removed", "reconcile"]
    path: Path | None = None


class IngestWorker:
    """Processes file events sequentially: debounce, index, remove, re-scan."""

    def __init__(
        self,
        store: DocumentStore,
        chunker: Chunker,
        docs_dir: Path,
        *,
        check_interval: float = 5.0,
        probe: Probe = stat_probe,
        clock: Clock = time.monotonic,
    ) -> None:
        self.store = store
        self.chunker = chunker
        self.docs_dir = docs_dir
        self.check_interval = check_interval
        self.tracker = StabilityTracker(probe, min_interval=check_interval, clock=clock)
        self._tasks: queue.Queue[_Task] = queue.Queue()
        self._locked_retries: dict[Path, int] = {}

    # --- called from the observer thread (thread-safe: only enqueue) ----------------------------

    def file_changed(self, path: Path) -> None:
        self._tasks.put(_Task("changed", path))

    def file_removed(self, path: Path) -> None:
        self._tasks.put(_Task("removed", path))

    def request_reconcile(self) -> None:
        self._tasks.put(_Task("reconcile"))

    # --- worker thread --------------------------------------------------------------------------

    def process_events(self, timeout: float = 0.0) -> int:
        """Handle all queued events; waits up to `timeout` s for the first one. Returns count."""
        handled = 0
        try:
            task = self._tasks.get(timeout=timeout) if timeout > 0 else self._tasks.get_nowait()
        except queue.Empty:
            return 0
        while True:
            self._handle(task)
            handled += 1
            try:
                task = self._tasks.get_nowait()
            except queue.Empty:
                return handled

    def _handle(self, task: _Task) -> None:
        if task.kind == "changed":
            assert task.path is not None
            self.tracker.touch(task.path)
        elif task.kind == "removed":
            assert task.path is not None
            self.tracker.discard(task.path)
            self._locked_retries.pop(task.path, None)
            try:
                remove_file(self.store, self.docs_dir, task.path)
            except Exception:
                logger.exception("%s: removing from index failed", task.path.name)
        else:
            logger.info("Directory deleted or moved, re-scanning %s", self.docs_dir)
            try:
                reconcile(self.store, self.chunker, self.docs_dir)
            except Exception:
                logger.exception("Re-scan of %s failed", self.docs_dir)

    def check_stable(self) -> list[Path]:
        """Index all files whose copy has finished. Returns the paths that were processed."""
        ready = self.tracker.check()
        for path in ready:
            self._index(path)
        return ready

    def _index(self, path: Path) -> None:
        try:
            index_file(self.store, self.chunker, self.docs_dir, path)
        except PdfExtractionError as exc:
            logger.error("%s: skipped, %s", path.name, exc)
        except (FileNotFoundError, NotADirectoryError):
            logger.info("%s: disappeared before it could be indexed", path.name)
        except PermissionError as exc:
            # Still opened exclusively by the copying program (Windows): try again later.
            retries = self._locked_retries.get(path, 0) + 1
            if retries <= MAX_LOCKED_RETRIES:
                self._locked_retries[path] = retries
                logger.info("%s: locked (%s), retry %d later", path.name, exc, retries)
                self.tracker.touch(path)
                return
            logger.error("%s: still locked after %d retries, skipped", path.name, retries - 1)
        except Exception:
            logger.exception("%s: indexing failed", path.name)
        self._locked_retries.pop(path, None)

    def run(self, stop: threading.Event) -> None:
        """Process events and stability checks until `stop` is set."""
        # Check often; the tracker itself enforces `check_interval` between two observations.
        tick = min(1.0, self.check_interval)
        next_check = time.monotonic() + tick
        while not stop.is_set():
            # Short waits keep Ctrl+C / SIGTERM responsive (Windows cannot interrupt long waits).
            wait = min(0.5, max(0.0, next_check - time.monotonic()))
            self.process_events(timeout=wait)
            if time.monotonic() >= next_check:
                if not stop.is_set():
                    self.check_stable()
                next_check = time.monotonic() + tick


class PdfEventHandler(FileSystemEventHandler):
    """Translates watchdog events into worker tasks; ignores everything but `*.pdf` files."""

    def __init__(self, worker: IngestWorker) -> None:
        self.worker = worker

    def on_created(self, event: FileSystemEvent) -> None:
        if not event.is_directory and is_pdf(_path(event.src_path)):
            self.worker.file_changed(_path(event.src_path))

    def on_modified(self, event: FileSystemEvent) -> None:
        self.on_created(event)

    def on_deleted(self, event: FileSystemEvent) -> None:
        if isinstance(event, DirDeletedEvent):
            self.worker.request_reconcile()
        elif is_pdf(_path(event.src_path)):
            self.worker.file_removed(_path(event.src_path))

    def on_moved(self, event: FileSystemEvent) -> None:
        if isinstance(event, DirMovedEvent):
            self.worker.request_reconcile()
            return
        src, dest = _path(event.src_path), _path(event.dest_path)
        if is_pdf(src):
            self.worker.file_removed(src)
        if is_pdf(dest) and _inside(dest, self.worker.docs_dir):
            self.worker.file_changed(dest)


def _path(raw: str | bytes) -> Path:
    return Path(os.fsdecode(raw))


def _inside(path: Path, directory: Path) -> bool:
    return path.resolve().is_relative_to(directory.resolve())


def run_watcher(
    store: DocumentStore,
    chunker: Chunker,
    docs_dir: Path,
    *,
    poll_seconds: float,
    stop: threading.Event,
    reconcile_first: bool = True,
) -> None:
    """Watch `docs_dir` until `stop` is set.

    The observer takes its first snapshot before the initial `reconcile`, so files added while
    reconciling are not missed (they arrive as events afterwards; unchanged ones are skipped
    by hash).
    """
    worker = IngestWorker(store, chunker, docs_dir, check_interval=poll_seconds)
    observer = PollingObserver(timeout=poll_seconds)
    observer.schedule(PdfEventHandler(worker), str(docs_dir), recursive=True)
    observer.start()
    try:
        if reconcile_first:
            reconcile(store, chunker, docs_dir, stop=stop)
        logger.info("Watching %s for PDFs (polling every %.1f s)", docs_dir, poll_seconds)
        worker.run(stop)
    finally:
        observer.stop()
        observer.join(timeout=10)
        logger.info("Watcher stopped")


def install_stop_handlers(stop: threading.Event) -> Callable[[], None]:
    """SIGINT/SIGTERM set `stop` (finish the current file, then exit); a second one aborts.

    On Windows SIGBREAK (Ctrl+Break) does the same. Returns a function that restores the
    previous handlers. No-op off the main thread.
    """
    if threading.current_thread() is not threading.main_thread():
        return lambda: None

    def handler(signum: int, _frame: object) -> None:
        if stop.is_set():
            raise KeyboardInterrupt
        logger.info(
            "%s received, stopping after the current file (again to abort)",
            signal.Signals(signum).name,
        )
        stop.set()

    signals = [signal.SIGINT, signal.SIGTERM]
    if hasattr(signal, "SIGBREAK"):  # Windows only
        signals.append(signal.SIGBREAK)
    previous = {sig: signal.signal(sig, handler) for sig in signals}

    def restore() -> None:
        for sig, old in previous.items():
            signal.signal(sig, old)

    return restore
