"""Download a slice of the FinanceBench open sample: report PDFs and their questions.

Usage::

    uv run python scripts/fetch_financebench.py [--docs N] [--out-dir data/docs]
                                                [--questions-out eval/financebench_questions.jsonl]

Source: https://github.com/patronus-ai/financebench (Patronus AI). Files used:

- ``data/financebench_open_source.jsonl``        – 150 questions (one JSON object per line)
- ``data/financebench_document_information.jsonl`` – metadata per report (company, type, period)
- ``pdfs/<doc_name>.pdf``                         – the reports themselves

License: FinanceBench is published under **CC BY-NC 4.0** (non-commercial). The PDFs and questions
are therefore never committed (both target paths are gitignored); this script fetches them.

Selection: the N reports (default 12) with the most questions in the open sample; ties are broken
alphabetically by ``doc_name`` so the selection is deterministic. PDFs that already exist are
skipped (idempotent); the questions file is rewritten each run with the same content.

Downloads are treated as data only: PDFs are checked for the ``%PDF-`` header and never executed.

Page numbering (checked 2026-12-15 with pypdf 7.4): the dataset's ``evidence_page_num`` is
**0-based**. For all 64 evidence items of the 52 questions about the 12 default reports, the
dataset's ``evidence_text_full_page`` matched the pypdf page at *index* ``evidence_page_num``
(token overlap >= 0.97), never a neighbouring page. Examples:

- ``financebench_id_00941`` (3M_2023Q2_10Q): ``evidence_page_num=0`` = the cover page, i.e. our
  page 1 – a 1-based dataset would never contain page 0.
- ``financebench_id_00222`` (AMD_2022_10K): ``evidence_page_num=55`` -> our page 56.
- ``financebench_id_00517`` (BOEING_2022_10K): ``evidence_page_num=61`` -> our page 62.

So our 1-based page = ``evidence_page_num + 1`` (``PAGE_OFFSET``). Use
:func:`dataset_page_to_pdf_page` whenever a dataset page is compared with a ``page`` from our
index; the questions file written here already contains the converted ``page`` next to the
original ``evidence_page_num``.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import httpx

RAW_BASE_URL = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
QUESTIONS_URL = f"{RAW_BASE_URL}/data/financebench_open_source.jsonl"
DOCUMENT_INFO_URL = f"{RAW_BASE_URL}/data/financebench_document_information.jsonl"
PDF_URL_TEMPLATE = RAW_BASE_URL + "/pdfs/{doc_name}.pdf"

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DOCS = 12
DEFAULT_OUT_DIR = PROJECT_ROOT / "data" / "docs"
DEFAULT_QUESTIONS_OUT = PROJECT_ROOT / "eval" / "financebench_questions.jsonl"

# Dataset `evidence_page_num` is 0-based; our pages (pypdf index + 1) are 1-based.
PAGE_OFFSET = 1

TIMEOUT = httpx.Timeout(120.0, connect=15.0)

# Question fields kept in the output (everything except bulky/irrelevant ones).
_QUESTION_FIELDS = (
    "financebench_id",
    "company",
    "doc_name",
    "question_type",
    "question_reasoning",
    "question",
    "answer",
    "justification",
)


class FetchError(RuntimeError):
    """Download or parsing of the dataset failed."""


def dataset_page_to_pdf_page(evidence_page_num: int) -> int:
    """Convert a FinanceBench `evidence_page_num` (0-based) to our 1-based page number."""
    return evidence_page_num + PAGE_OFFSET


def pdf_filename(doc_name: str) -> str:
    """File name of a report in the docs dir (also its `source` in the index)."""
    return f"{doc_name}.pdf"


def parse_jsonl(text: str, what: str) -> list[dict[str, Any]]:
    """Parse JSON Lines, skipping blank lines; raise `FetchError` with the line number on errors."""
    records: list[dict[str, Any]] = []
    for line_no, line in enumerate(text.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise FetchError(f"{what}: invalid JSON on line {line_no}: {exc}") from exc
        if not isinstance(record, dict):
            raise FetchError(f"{what}: line {line_no} is not a JSON object")
        records.append(record)
    return records


def select_documents(questions: Iterable[dict[str, Any]], n: int) -> list[tuple[str, int]]:
    """Return the `n` doc names with the most questions as `(doc_name, count)`.

    Sorted by count (descending), ties broken alphabetically by doc name.
    """
    if n < 1:
        raise ValueError("n must be at least 1")
    counts = Counter(q["doc_name"] for q in questions)
    ranked = sorted(counts.items(), key=lambda item: (-item[1], item[0]))
    return ranked[:n]


def build_question_record(question: dict[str, Any]) -> dict[str, Any]:
    """Reduce a dataset question to the fields we need and add our 1-based evidence pages."""
    record = {field: question.get(field) for field in _QUESTION_FIELDS}
    record["source"] = pdf_filename(question["doc_name"])
    record["evidence"] = [
        {
            "doc_name": ev["doc_name"],
            "source": pdf_filename(ev["doc_name"]),
            "evidence_page_num": ev["evidence_page_num"],
            "page": dataset_page_to_pdf_page(ev["evidence_page_num"]),
            "evidence_text": ev.get("evidence_text", ""),
        }
        for ev in question.get("evidence", [])
    ]
    return record


def select_questions(
    questions: Iterable[dict[str, Any]], doc_names: Iterable[str]
) -> list[dict[str, Any]]:
    """Questions about the selected docs (dataset order), converted with `build_question_record`."""
    wanted = set(doc_names)
    return [build_question_record(q) for q in questions if q["doc_name"] in wanted]


# --- network / file I/O -------------------------------------------------------------------------


def _get_text(client: httpx.Client, url: str) -> str:
    try:
        response = client.get(url)
        response.raise_for_status()
    except httpx.HTTPStatusError as exc:
        raise FetchError(f"HTTP {exc.response.status_code} for {url}") from exc
    except httpx.HTTPError as exc:
        raise FetchError(f"Download failed for {url}: {exc}") from exc
    return response.text


def download_pdf(client: httpx.Client, doc_name: str, out_dir: Path) -> tuple[Path, bool]:
    """Download one report PDF unless it exists. Returns `(path, downloaded)`."""
    target = out_dir / pdf_filename(doc_name)
    if target.exists() and target.stat().st_size > 0:
        return target, False

    url = PDF_URL_TEMPLATE.format(doc_name=doc_name)
    partial = target.with_name(target.name + ".part")
    try:
        with client.stream("GET", url) as response:
            response.raise_for_status()
            with partial.open("wb") as fh:
                for chunk in response.iter_bytes():
                    fh.write(chunk)
        with partial.open("rb") as fh:
            if fh.read(5) != b"%PDF-":
                raise FetchError(f"{url} did not return a PDF (missing %PDF- header)")
        partial.replace(target)
    except httpx.HTTPStatusError as exc:
        raise FetchError(f"HTTP {exc.response.status_code} for {url}") from exc
    except httpx.HTTPError as exc:
        raise FetchError(f"Download failed for {url}: {exc}") from exc
    finally:
        partial.unlink(missing_ok=True)
    return target, True


def count_pages(path: Path) -> int | None:
    """Number of pages according to pypdf, or None if the file cannot be read."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        return len(PdfReader(path).pages)
    except (PyPdfError, OSError, ValueError):
        return None


def write_jsonl(path: Path, records: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def run(n_docs: int, out_dir: Path, questions_out: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with httpx.Client(timeout=TIMEOUT, follow_redirects=True) as client:
        questions = parse_jsonl(_get_text(client, QUESTIONS_URL), "questions")
        doc_info = {
            d["doc_name"]: d
            for d in parse_jsonl(_get_text(client, DOCUMENT_INFO_URL), "document information")
        }

        selected = select_documents(questions, n_docs)
        print(f"{len(questions)} questions in the open sample; selected {len(selected)} reports:")

        total_pages = 0
        for doc_name, n_questions in selected:
            path, downloaded = download_pdf(client, doc_name, out_dir)
            pages = count_pages(path)
            total_pages += pages or 0
            info = doc_info.get(doc_name, {})
            kind = f"{info.get('doc_type', '?')} {info.get('doc_period', '?')}"
            status = "downloaded" if downloaded else "exists"
            print(
                f"  {doc_name:<45} {kind:<16} {n_questions} questions, "
                f"{pages if pages is not None else '?':>4} pages  [{status}]"
            )

    records = select_questions(questions, [doc for doc, _ in selected])
    write_jsonl(questions_out, records)
    print(
        f"Summary: {len(selected)} PDFs in {out_dir}, {total_pages} pages total, "
        f"{len(records)} questions -> {questions_out}"
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--docs", type=int, default=DEFAULT_DOCS, help="number of reports (default 12)"
    )
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="PDF target folder")
    parser.add_argument(
        "--questions-out", type=Path, default=DEFAULT_QUESTIONS_OUT, help="questions JSONL file"
    )
    args = parser.parse_args(argv)
    if args.docs < 1:
        parser.error("--docs must be at least 1")
    try:
        run(args.docs, args.out_dir, args.questions_out)
    except FetchError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
