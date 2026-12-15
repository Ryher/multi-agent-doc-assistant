"""Application settings, read from environment variables and an optional `.env` file."""

from functools import lru_cache
from pathlib import Path

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """All configuration of the assistant (see SPEC.md section 8)."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
    )

    # LLM (Anthropic Claude)
    anthropic_api_key: SecretStr | None = None
    claude_model: str = "claude-sonnet-5-5"
    claude_fast_model: str = "claude-haiku-5-5"

    # Embeddings (local, fastembed)
    embedding_model: str = "BAAI/bge-base-en-v1.5"
    embedding_dimensions: int = 768
    embedding_cache_dir: Path = Path("/models")

    # Chunking
    chunk_size: int = 1000
    chunk_overlap: int = 150

    # Services
    qdrant_url: str = "http://qdrant:6333"
    qdrant_collection: str = "company_docs"
    mcp_docs_url: str = "http://mcp-docs:8001/mcp"

    # Ingestion
    docs_dir: Path = Path("/data/docs")
    watch_poll_seconds: float = 5

    # API / state
    sqlite_path: Path = Path("/data/state/checkpoints.sqlite")
    api_key: SecretStr | None = None
    log_level: str = "INFO"

    @field_validator("anthropic_api_key", "api_key", mode="before")
    @classmethod
    def _empty_secret_is_none(cls, value: object) -> object:
        """Treat empty or whitespace-only secrets (e.g. `API_KEY=` in `.env`) as unset."""
        if isinstance(value, str) and not value.strip():
            return None
        return value


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide settings instance (cached)."""
    return Settings()
