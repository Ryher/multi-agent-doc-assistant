"""Pure logic of scripts/fetch_financebench.py (no network: HTTP goes to httpx.MockTransport)."""

import importlib.util
import json
from pathlib import Path

import httpx
import pytest

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_financebench.py"
_spec = importlib.util.spec_from_file_location("fetch_financebench", _SCRIPT)
assert _spec is not None and _spec.loader is not None
fb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(fb)


def _question(qid: str, doc: str, pages: list[int]) -> dict:
    return {
        "financebench_id": qid,
        "company": doc.split("_")[0],
        "doc_name": doc,
        "question_type": "metrics-generated",
        "question_reasoning": "Information extraction",
        "domain_question_num": None,
        "question": f"Question {qid}?",
        "answer": "42",
        "justification": "because",
        "dataset_subset_label": "OPEN_SOURCE",
        "evidence": [
            {
                "evidence_text": f"evidence {p}",
                "doc_name": doc,
                "evidence_page_num": p,
                "evidence_text_full_page": "a very long page text",
            }
            for p in pages
        ],
    }


SAMPLE = [
    _question("q1", "BETA_2022_10K", [5]),
    _question("q2", "ALPHA_2022_10K", [0]),
    _question("q3", "BETA_2022_10K", [7, 8]),
    _question("q4", "GAMMA_2022_10K", [1]),
    _question("q5", "ALPHA_2022_10K", [2]),
    _question("q6", "BETA_2022_10K", [9]),
    _question("q7", "DELTA_2022_10K", [3]),
]


def test_select_documents_by_question_count_with_alphabetical_ties():
    assert fb.select_documents(SAMPLE, 3) == [
        ("BETA_2022_10K", 3),
        ("ALPHA_2022_10K", 2),
        ("DELTA_2022_10K", 1),  # tie with GAMMA, alphabetical
    ]


def test_select_documents_n_larger_than_available():
    assert len(fb.select_documents(SAMPLE, 100)) == 4


def test_select_documents_rejects_zero():
    with pytest.raises(ValueError):
        fb.select_documents(SAMPLE, 0)


def test_dataset_pages_are_zero_based():
    assert fb.PAGE_OFFSET == 1
    assert fb.dataset_page_to_pdf_page(0) == 1
    assert fb.dataset_page_to_pdf_page(55) == 56


def test_select_questions_keeps_needed_fields_and_converts_pages():
    records = fb.select_questions(SAMPLE, ["BETA_2022_10K"])

    assert [r["financebench_id"] for r in records] == ["q1", "q3", "q6"]
    q3 = records[1]
    assert q3["source"] == "BETA_2022_10K.pdf"
    assert q3["question"] == "Question q3?"
    assert q3["answer"] == "42"
    assert q3["question_type"] == "metrics-generated"
    assert [(e["evidence_page_num"], e["page"]) for e in q3["evidence"]] == [(7, 8), (8, 9)]
    assert q3["evidence"][0]["evidence_text"] == "evidence 7"
    assert "evidence_text_full_page" not in q3["evidence"][0]
    assert "dataset_subset_label" not in q3


def test_parse_jsonl():
    text = "\n".join(json.dumps(q) for q in SAMPLE[:2]) + "\n\n"

    assert fb.parse_jsonl(text, "questions") == SAMPLE[:2]


def test_parse_jsonl_reports_bad_line():
    with pytest.raises(fb.FetchError, match="line 2"):
        fb.parse_jsonl('{"a": 1}\nnot json\n', "questions")


def _client(handler) -> httpx.Client:
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_download_pdf_writes_file(tmp_path):
    requested: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        requested.append(str(request.url))
        return httpx.Response(200, content=b"%PDF-1.7 fake")

    with _client(handler) as client:
        path, downloaded = fb.download_pdf(client, "ALPHA_2022_10K", tmp_path)

    assert downloaded
    assert path == tmp_path / "ALPHA_2022_10K.pdf"
    assert path.read_bytes() == b"%PDF-1.7 fake"
    assert requested == [fb.PDF_URL_TEMPLATE.format(doc_name="ALPHA_2022_10K")]


def test_download_pdf_skips_existing_file(tmp_path):
    (tmp_path / "ALPHA_2022_10K.pdf").write_bytes(b"%PDF-existing")

    def handler(request: httpx.Request) -> httpx.Response:
        raise AssertionError("must not download an existing file")

    with _client(handler) as client:
        path, downloaded = fb.download_pdf(client, "ALPHA_2022_10K", tmp_path)

    assert not downloaded
    assert path.read_bytes() == b"%PDF-existing"


@pytest.mark.parametrize(
    ("response", "message"),
    [
        (httpx.Response(404), "HTTP 404"),
        (httpx.Response(200, content=b"<html>not a pdf</html>"), "did not return a PDF"),
    ],
)
def test_download_pdf_errors_leave_no_file(tmp_path, response, message):
    with (
        _client(lambda request: response) as client,
        pytest.raises(fb.FetchError, match=message),
    ):
        fb.download_pdf(client, "ALPHA_2022_10K", tmp_path)

    assert list(tmp_path.iterdir()) == []
