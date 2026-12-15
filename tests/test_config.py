from pathlib import Path

import pytest

from assistant.config import Settings, get_settings

# SPEC.md section 8
SPEC_ENV_VARS = {
    "ANTHROPIC_API_KEY",
    "CLAUDE_MODEL",
    "CLAUDE_FAST_MODEL",
    "EMBEDDING_MODEL",
    "EMBEDDING_DIMENSIONS",
    "EMBEDDING_CACHE_DIR",
    "CHUNK_SIZE",
    "CHUNK_OVERLAP",
    "QDRANT_URL",
    "QDRANT_COLLECTION",
    "MCP_DOCS_URL",
    "DOCS_DIR",
    "WATCH_POLL_SECONDS",
    "SQLITE_PATH",
    "API_KEY",
    "LOG_LEVEL",
}


def test_defaults_without_env_file(make_settings):
    settings = make_settings()

    assert settings.anthropic_api_key is None
    assert settings.claude_model == "claude-sonnet-5-5"
    assert settings.claude_fast_model == "claude-haiku-5-5"
    assert settings.embedding_model == "BAAI/bge-base-en-v1.5"
    assert settings.embedding_dimensions == 768
    assert settings.embedding_cache_dir == Path("/models")
    assert settings.chunk_size == 1000
    assert settings.chunk_overlap == 150
    assert settings.qdrant_url == "http://qdrant:6333"
    assert settings.qdrant_collection == "company_docs"
    assert settings.mcp_docs_url == "http://mcp-docs:8001/mcp"
    assert settings.docs_dir == Path("/data/docs")
    assert settings.watch_poll_seconds == 5
    assert settings.sqlite_path == Path("/data/state/checkpoints.sqlite")
    assert settings.api_key is None
    assert settings.log_level == "INFO"


def test_every_spec_variable_is_a_field():
    fields = {name.upper() for name in Settings.model_fields}
    assert fields == SPEC_ENV_VARS


def test_env_vars_override_defaults(monkeypatch: pytest.MonkeyPatch, make_settings):
    monkeypatch.setenv("CLAUDE_MODEL", "claude-opus-5-5")
    monkeypatch.setenv("embedding_dimensions", "384")  # case-insensitive
    monkeypatch.setenv("CHUNK_SIZE", "500")
    monkeypatch.setenv("DOCS_DIR", "/tmp/docs")
    monkeypatch.setenv("WATCH_POLL_SECONDS", "0.5")
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-ant-test")

    settings = make_settings()

    assert settings.claude_model == "claude-opus-5-5"
    assert settings.embedding_dimensions == 384
    assert settings.chunk_size == 500
    assert settings.docs_dir == Path("/tmp/docs")
    assert settings.watch_poll_seconds == 0.5
    assert settings.anthropic_api_key is not None
    assert settings.anthropic_api_key.get_secret_value() == "sk-ant-test"


def test_env_file_is_read(tmp_path: Path):
    env_file = tmp_path / "test.env"
    env_file.write_text("QDRANT_COLLECTION=from_file\nAPI_KEY=file-secret\n", encoding="utf-8")

    settings = Settings(_env_file=env_file)

    assert settings.qdrant_collection == "from_file"
    assert settings.api_key is not None
    assert settings.api_key.get_secret_value() == "file-secret"


def test_empty_secrets_are_treated_as_unset(monkeypatch: pytest.MonkeyPatch, make_settings):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "")
    monkeypatch.setenv("API_KEY", "  ")

    settings = make_settings()

    assert settings.anthropic_api_key is None
    assert settings.api_key is None


def test_secrets_not_exposed_in_repr(make_settings):
    settings = make_settings(anthropic_api_key="sk-ant-very-secret", api_key="api-very-secret")

    for text in (repr(settings), str(settings), settings.model_dump_json()):
        assert "sk-ant-very-secret" not in text
        assert "api-very-secret" not in text


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    monkeypatch.chdir(tmp_path)  # no real .env in the working directory
    get_settings.cache_clear()
    try:
        assert get_settings() is get_settings()
    finally:
        get_settings.cache_clear()
