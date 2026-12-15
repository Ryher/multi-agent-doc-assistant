import pytest

from assistant.rag.chunking import Chunk, Chunker
from assistant.rag.pdf import PageText


def _words(prefix: str, n: int) -> str:
    return " ".join(f"{prefix}{i}" for i in range(n))


def test_chunks_respect_size_and_never_span_pages():
    pages = [
        PageText(1, _words("alpha", 120)),
        PageText(2, "Short page."),
        PageText(4, _words("gamma", 200)),
    ]

    chunks = Chunker(chunk_size=200, chunk_overlap=40).split("reports/a.pdf", pages)

    texts_by_page = {p.page: p.text for p in pages}
    assert len(chunks) > len(pages)
    for chunk in chunks:
        assert chunk.source == "reports/a.pdf"
        assert 0 < len(chunk.text) <= 200
        # The chunk is a substring of its own page -> it does not span pages.
        assert chunk.text in texts_by_page[chunk.page]
    assert {c.page for c in chunks} == {1, 2, 4}
    assert [c.page for c in chunks] == sorted(c.page for c in chunks)


def test_chunk_index_runs_across_the_document():
    pages = [PageText(1, _words("a", 100)), PageText(2, _words("b", 100))]

    chunks = Chunker(chunk_size=150, chunk_overlap=20).split("a.pdf", pages)

    assert [c.chunk_index for c in chunks] == list(range(len(chunks)))


def test_chunks_overlap_within_a_page():
    chunks = Chunker(chunk_size=100, chunk_overlap=30).split(
        "a.pdf", [PageText(1, _words("w", 80))]
    )

    for prev, nxt in zip(chunks, chunks[1:], strict=False):
        assert prev.text.split()[-1] in nxt.text.split()


def test_short_page_is_one_chunk():
    chunks = Chunker(1000, 150).split("a.pdf", [PageText(7, "Only one sentence.")])

    assert chunks == [Chunk(source="a.pdf", page=7, chunk_index=0, text="Only one sentence.")]


def test_no_pages_no_chunks():
    assert Chunker(1000, 150).split("a.pdf", []) == []


def test_from_settings(make_settings):
    chunker = Chunker.from_settings(make_settings(chunk_size=500, chunk_overlap=50))

    assert (chunker.chunk_size, chunker.chunk_overlap) == (500, 50)


@pytest.mark.parametrize(("size", "overlap"), [(0, 0), (100, 100), (100, -1)])
def test_invalid_sizes_rejected(size: int, overlap: int):
    with pytest.raises(ValueError):
        Chunker(size, overlap)
