import pytest

from assistant.rag.pdf import PageText, PdfExtractionError, extract_pages, normalize_whitespace


def test_pages_are_numbered_from_one_and_empty_pages_skipped(make_pdf):
    path = make_pdf(["Revenue grew in 2022.", "", "Net income fell slightly."])

    pages = extract_pages(path)

    assert pages == [
        PageText(page=1, text="Revenue grew in 2022."),
        PageText(page=3, text="Net income fell slightly."),
    ]


def test_accepts_str_path(make_pdf):
    path = make_pdf(["Hello"])

    assert extract_pages(str(path)) == [PageText(1, "Hello")]


def test_long_page_text_is_kept_complete(make_pdf):
    text = " ".join(f"word{i}" for i in range(400))

    (page,) = extract_pages(make_pdf([text]))

    assert page.text.split() == text.split()


def test_broken_file_raises(tmp_path):
    path = tmp_path / "broken.pdf"
    path.write_bytes(b"this is not a pdf at all")

    with pytest.raises(PdfExtractionError, match="broken.pdf"):
        extract_pages(path)


def test_truncated_pdf_raises(make_pdf):
    path = make_pdf(["Some text"])
    path.write_bytes(path.read_bytes()[:200])

    with pytest.raises(PdfExtractionError):
        extract_pages(path)


def test_missing_file_raises(tmp_path):
    with pytest.raises(PdfExtractionError, match="not found"):
        extract_pages(tmp_path / "missing.pdf")


def test_pdf_without_text_raises(make_pdf):
    path = make_pdf(["", ""])

    with pytest.raises(PdfExtractionError, match="no extractable text"):
        extract_pages(path)


def test_password_protected_pdf_raises(make_pdf):
    path = make_pdf(["Confidential"], owner_password="owner", user_password="user")

    with pytest.raises(PdfExtractionError, match="password"):
        extract_pages(path)


def test_owner_password_only_pdf_is_readable(make_pdf):
    path = make_pdf(["Readable anyway"], owner_password="owner")

    assert extract_pages(path) == [PageText(1, "Readable anyway")]


def test_normalize_whitespace():
    raw = "  Total  revenue \t 1,234 \r\n \n\n\n\nNet   income\x00 \n"

    assert normalize_whitespace(raw) == "Total revenue 1,234\n\nNet income"
