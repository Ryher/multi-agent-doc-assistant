"""Startup helpers of `python -m assistant.mcp_server` (no Qdrant, no model)."""

import pytest

from assistant.mcp_server import DEFAULT_HOST, DEFAULT_PORT
from assistant.mcp_server import __main__ as entry
from assistant.rag.store import CollectionConfigError


class FlakyStore:
    def __init__(self, failures: int, error: Exception | None = None) -> None:
        self.failures = failures
        self.error = error or ConnectionError("connection refused")
        self.calls = 0

    def ensure_collection(self) -> None:
        self.calls += 1
        if self.calls <= self.failures:
            raise self.error


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    sleeps: list[float] = []
    monkeypatch.setattr(entry.time, "sleep", sleeps.append)
    return sleeps


def test_wait_for_collection_retries_until_reachable(no_sleep: list[float]) -> None:
    store = FlakyStore(failures=3)
    entry.wait_for_collection(store, timeout=60)  # type: ignore[arg-type]
    assert store.calls == 4
    assert no_sleep == [1.0, 2.0, 4.0]  # exponential backoff


def test_wait_for_collection_gives_up(no_sleep: list[float]) -> None:
    store = FlakyStore(failures=10**6)
    with pytest.raises(RuntimeError, match="Qdrant not reachable"):
        entry.wait_for_collection(store, timeout=0)  # type: ignore[arg-type]


def test_wait_for_collection_does_not_retry_config_errors(no_sleep: list[float]) -> None:
    store = FlakyStore(failures=1, error=CollectionConfigError("vector size 384"))
    with pytest.raises(CollectionConfigError):
        entry.wait_for_collection(store)  # type: ignore[arg-type]
    assert store.calls == 1
    assert no_sleep == []


def test_cli_defaults_and_overrides() -> None:
    args = entry.parse_args([])
    assert (args.host, args.port) == (DEFAULT_HOST, DEFAULT_PORT) == ("0.0.0.0", 8001)
    args = entry.parse_args(["--host", "127.0.0.1", "--port", "9001"])
    assert (args.host, args.port) == ("127.0.0.1", 9001)
