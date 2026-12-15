"""Loading and selecting the eval questions.

FinanceBench questions come from ``eval/financebench_questions.jsonl`` (written by
``scripts/fetch_financebench.py``; gitignored because of the CC BY-NC 4.0 license). Each record has
``financebench_id``, ``question``, ``answer``, ``doc_name``, ``question_type`` and ``evidence``
items with the dataset's 0-based ``evidence_page_num`` plus our converted 1-based ``page``.

The extra questions (``eval/extra_questions.yaml``) cannot be answered from the documents; the
expected outcome is "not found".
"""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

EVAL_DIR = Path(__file__).resolve().parent
DEFAULT_FINANCEBENCH_PATH = EVAL_DIR / "financebench_questions.jsonl"
DEFAULT_EXTRA_PATH = EVAL_DIR / "extra_questions.yaml"

# Same rule as scripts/fetch_financebench.py (PAGE_OFFSET): the dataset's `evidence_page_num` is
# 0-based, our pages (pypdf index + 1) are 1-based. Only needed for records without `page`.
DATASET_PAGE_OFFSET = 1

QuestionKind = Literal["financebench", "not_found"]


class QuestionFileError(ValueError):
    """A question file is missing or malformed."""


@dataclass(frozen=True)
class ExpectedPage:
    """A page that contains the evidence for a question (1-based, like our index)."""

    source: str  # file name in data/docs, e.g. "3M_2022_10K.pdf"
    page: int


@dataclass(frozen=True)
class EvalQuestion:
    id: str
    question: str
    kind: QuestionKind
    reference_answer: str | None = None
    justification: str | None = None
    question_type: str | None = None  # FinanceBench: domain-relevant / novel-generated / ...
    question_reasoning: str | None = None
    company: str | None = None
    source: str | None = None  # expected document
    expected_pages: tuple[ExpectedPage, ...] = field(default_factory=tuple)
    note: str | None = None

    @property
    def type_label(self) -> str:
        """Short type for tables and the per-type breakdown."""
        if self.kind == "not_found":
            return "not-found"
        return self.question_type or "unknown"


def pdf_name(doc_name: str) -> str:
    """`3M_2022_10K` -> `3M_2022_10K.pdf` (names that already end in .pdf stay as they are)."""
    name = doc_name.strip()
    return name if name.lower().endswith(".pdf") else f"{name}.pdf"


def _expected_pages(record: dict[str, Any]) -> tuple[ExpectedPage, ...]:
    pages: list[ExpectedPage] = []
    for item in record.get("evidence") or []:
        doc = item.get("source") or item.get("doc_name") or record.get("doc_name")
        if not doc:
            continue
        if item.get("page") is not None:
            page = int(item["page"])
        elif item.get("evidence_page_num") is not None:
            page = int(item["evidence_page_num"]) + DATASET_PAGE_OFFSET
        else:
            continue
        expected = ExpectedPage(source=pdf_name(doc), page=page)
        if expected not in pages:
            pages.append(expected)
    return tuple(pages)


def financebench_question(record: dict[str, Any]) -> EvalQuestion:
    """Convert one JSONL record into an `EvalQuestion`."""
    try:
        qid = str(record["financebench_id"])
        question = str(record["question"])
    except KeyError as exc:
        raise QuestionFileError(f"FinanceBench record without {exc.args[0]!r}") from exc
    doc = record.get("source") or record.get("doc_name")
    return EvalQuestion(
        id=qid,
        question=question,
        kind="financebench",
        reference_answer=record.get("answer"),
        justification=record.get("justification") or None,
        question_type=record.get("question_type"),
        question_reasoning=record.get("question_reasoning"),
        company=record.get("company"),
        source=pdf_name(doc) if doc else None,
        expected_pages=_expected_pages(record),
    )


def parse_financebench(lines: Iterable[str]) -> list[EvalQuestion]:
    """Parse FinanceBench JSON Lines (blank lines are skipped)."""
    questions: list[EvalQuestion] = []
    for line_no, line in enumerate(lines, start=1):
        if not line.strip():
            continue
        try:
            record = json.loads(line)
        except json.JSONDecodeError as exc:
            raise QuestionFileError(f"invalid JSON on line {line_no}: {exc}") from exc
        if not isinstance(record, dict):
            raise QuestionFileError(f"line {line_no} is not a JSON object")
        questions.append(financebench_question(record))
    return questions


def load_financebench(path: Path = DEFAULT_FINANCEBENCH_PATH) -> list[EvalQuestion]:
    if not path.is_file():
        raise QuestionFileError(
            f"{path} not found. Fetch it with: uv run python scripts/fetch_financebench.py"
        )
    with path.open(encoding="utf-8") as handle:
        return parse_financebench(handle)


def parse_extra(data: Any) -> list[EvalQuestion]:
    """Parse the YAML document of the extra questions (`{"questions": [{id, question, ...}]}`)."""
    items = data.get("questions") if isinstance(data, dict) else data
    if not isinstance(items, list):
        raise QuestionFileError("extra questions: expected a list under 'questions'")
    questions: list[EvalQuestion] = []
    for n, item in enumerate(items, start=1):
        if not isinstance(item, dict) or not item.get("id") or not item.get("question"):
            raise QuestionFileError(f"extra question #{n} needs 'id' and 'question'")
        expected = item.get("expected", "not_found")
        if expected != "not_found":
            raise QuestionFileError(
                f"extra question {item['id']}: unsupported expected outcome {expected!r}"
            )
        questions.append(
            EvalQuestion(
                id=str(item["id"]),
                question=str(item["question"]),
                kind="not_found",
                note=item.get("note"),
            )
        )
    return questions


def load_extra(path: Path = DEFAULT_EXTRA_PATH) -> list[EvalQuestion]:
    if not path.is_file():
        raise QuestionFileError(f"{path} not found")
    with path.open(encoding="utf-8") as handle:
        return parse_extra(yaml.safe_load(handle))


def matches_id(question_id: str, wanted: str) -> bool:
    """`--ids` accepts the full id (`financebench_id_00499`), `fb_00499` or just `00499`."""
    wanted = wanted.strip()
    if wanted == question_id:
        return True
    short = wanted.removeprefix("fb_")
    return bool(short) and question_id.endswith(f"_{short}")


def short_id(question_id: str) -> str:
    """Compact id for console tables: `financebench_id_00499` -> `fb_00499`."""
    return question_id.replace("financebench_id_", "fb_")


def select_questions(
    financebench: Sequence[EvalQuestion],
    extra: Sequence[EvalQuestion],
    *,
    limit: int | None = None,
    ids: Sequence[str] | None = None,
    include_extra: bool = True,
) -> list[EvalQuestion]:
    """Pick the questions for a run.

    `ids` filters both sets; `limit` then caps the FinanceBench questions (file order). Extra
    questions are appended unless `include_extra` is False (or `ids` excludes them).
    Raises `QuestionFileError` for ids that match no question.
    """
    if limit is not None and limit < 0:
        raise ValueError("limit must not be negative")
    wanted = [i for i in (ids or []) if i.strip()]

    def keep(question: EvalQuestion) -> bool:
        return not wanted or any(matches_id(question.id, w) for w in wanted)

    if wanted:
        everything = [*financebench, *extra]
        unknown = [w for w in wanted if not any(matches_id(q.id, w) for q in everything)]
        if unknown:
            raise QuestionFileError(f"unknown question ids: {', '.join(unknown)}")

    selected = [q for q in financebench if keep(q)]
    if limit is not None:
        selected = selected[:limit]
    if include_extra:
        selected.extend(q for q in extra if keep(q))
    return selected
