from pathlib import Path

import pytest
from fpdf import FPDF

from assistant.config import Settings


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Remove all settings variables so the developer's shell cannot leak into tests."""
    for name in Settings.model_fields:
        monkeypatch.delenv(name.upper(), raising=False)


@pytest.fixture
def make_settings():
    """Build Settings without reading any `.env` file from disk."""

    def _make(**overrides: object) -> Settings:
        return Settings(_env_file=None, **overrides)

    return _make


@pytest.fixture
def make_pdf(tmp_path: Path):
    """Write a small PDF with one entry of `pages` per page ("" = page without text)."""

    def _make(pages: list[str], name: str = "doc.pdf", **encryption: str) -> Path:
        pdf = FPDF()
        pdf.set_font("Helvetica", size=11)
        for text in pages:
            pdf.add_page()
            if text:
                pdf.multi_cell(0, 6, text)
        if encryption:
            pdf.set_encryption(**encryption)
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(bytes(pdf.output()))
        return path

    return _make
