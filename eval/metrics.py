"""Per-question results and the metrics of SPEC section 9.2 (pure functions, no I/O).

Retrieval is judged against the dataset's evidence pages, converted to our 1-based pages:

- ``hit_any``  – an expected (file, page) is anywhere in the final ``evidence`` list. The list is
  merged over all searches of the turn (up to 3 calls x top_k per round, 2 rounds), so it can hold
  far more than 5 items.
- ``hit_top5`` – an expected (file, page) is among the 5 best-scored evidence items: the
  "hit@5" of SPEC section 9.2 in the strict sense.
- ``doc_hit``  – the expected *file* is anywhere in the evidence (softer: right report found).
- ``cited_hit`` – an expected page is among the passages the answer cites with ``[n]``.
"""

from __future__ import annotations

import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import PurePath
from typing import Any, Literal

from eval.data import EvalQuestion, ExpectedPage
from eval.usage import estimate_cost, merge_usage

TOP_K = 5

Verdict = Literal["correct", "partially_correct", "incorrect"]
NotFoundVerdict = Literal["not_found", "answered"]
VERDICT_SCORE: dict[str, float] = {"correct": 1.0, "partially_correct": 0.5, "incorrect": 0.0}

_CITATION = re.compile(r"\[(\d+(?:\s*[,;]\s*\d+)*)\]")


def normalize_source(name: str) -> str:
    """Comparable file name: base name only, `.pdf` suffix, case-insensitive."""
    base = PurePath(name.replace("\\", "/")).name.strip()
    if not base.lower().endswith(".pdf"):
        base += ".pdf"
    return base.casefold()


def _get(item: Any, key: str) -> Any:
    return item.get(key) if isinstance(item, Mapping) else getattr(item, key, None)


def _page_keys(items: Iterable[Any]) -> set[tuple[str, int]]:
    keys = set()
    for item in items:
        source, page = _get(item, "source"), _get(item, "page")
        if source is not None and page is not None:
            keys.add((normalize_source(str(source)), int(page)))
    return keys


def top_scored(evidence: Sequence[Any], k: int = TOP_K) -> list[Any]:
    """The `k` evidence items with the highest score (stable for equal scores)."""
    return sorted(evidence, key=lambda item: _get(item, "score") or 0.0, reverse=True)[:k]


def retrieval_hits(
    evidence: Sequence[Any], expected: Sequence[ExpectedPage], k: int = TOP_K
) -> dict[str, bool | None]:
    """`hit_any`, `hit_top5` and `doc_hit` for one question (all None without expected pages)."""
    if not expected:
        return {"hit_any": None, "hit_top5": None, "doc_hit": None}
    wanted = _page_keys(expected)
    wanted_docs = {source for source, _ in wanted}
    found_docs = {normalize_source(str(_get(item, "source") or "")) for item in evidence}
    return {
        "hit_any": bool(_page_keys(evidence) & wanted),
        "hit_top5": bool(_page_keys(top_scored(evidence, k)) & wanted),
        "doc_hit": bool(found_docs & wanted_docs),
    }


def cited_numbers(answer: str) -> set[int]:
    """Numbers of the `[n]` markers in an answer (`[1]`, `[1, 2]`, `[1][3]`)."""
    numbers: set[int] = set()
    for match in _CITATION.finditer(answer or ""):
        numbers.update(int(n) for n in re.split(r"\s*[,;]\s*", match.group(1)))
    return numbers


def cited_hit(
    answer: str, evidence: Sequence[Any], expected: Sequence[ExpectedPage]
) -> bool | None:
    """True if a passage cited with `[n]` (1-based position in `evidence`) is an expected page."""
    if not expected:
        return None
    cited = [evidence[n - 1] for n in sorted(cited_numbers(answer)) if 1 <= n <= len(evidence)]
    return bool(_page_keys(cited) & _page_keys(expected))


# --- per-question result ------------------------------------------------------------------------


@dataclass
class QuestionResult:
    id: str
    kind: str
    type: str
    question: str
    status: Literal["ok", "error"] = "ok"
    error: str | None = None
    attempts: int = 1
    answer: str | None = None
    route: str | None = None
    grounded: bool | None = None
    iterations: int | None = None
    evidence: list[dict[str, Any]] = field(default_factory=list)
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    latency_s: float | None = None
    usage: dict[str, dict[str, int]] = field(default_factory=dict)
    judge_usage: dict[str, dict[str, int]] = field(default_factory=dict)
    hit_any: bool | None = None
    hit_top5: bool | None = None
    doc_hit: bool | None = None
    cited_hit: bool | None = None
    verdict: str | None = None
    verdict_reason: str | None = None
    judge_error: str | None = None
    reference_answer: str | None = None
    expected_pages: list[dict[str, Any]] = field(default_factory=list)

    @classmethod
    def for_question(cls, question: EvalQuestion, **values: Any) -> QuestionResult:
        return cls(
            id=question.id,
            kind=question.kind,
            type=question.type_label,
            question=question.question,
            reference_answer=question.reference_answer,
            expected_pages=[asdict(page) for page in question.expected_pages],
            **values,
        )

    @property
    def ok(self) -> bool:
        return self.status == "ok"

    @property
    def tool_call_count(self) -> int:
        return len(self.tool_calls)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


# --- aggregation --------------------------------------------------------------------------------


def rate(values: Iterable[bool | None]) -> float | None:
    """Share of True among the non-None values (None if there are none)."""
    known = [bool(v) for v in values if v is not None]
    return round(sum(known) / len(known), 4) if known else None


def _mean(values: Iterable[float | None]) -> float | None:
    known = [v for v in values if v is not None]
    return round(statistics.fmean(known), 4) if known else None


def _counts(results: Sequence[QuestionResult]) -> dict[str, int]:
    return {
        "n": len(results),
        "completed": sum(r.ok for r in results),
        "errors": sum(not r.ok for r in results),
    }


def summarize_answers(results: Sequence[QuestionResult]) -> dict[str, Any]:
    """Metrics of FinanceBench questions. Rates are over completed (non-error) questions;
    answer metrics over questions the judge rated."""
    done = [r for r in results if r.ok]
    judged = [r for r in done if r.verdict in VERDICT_SCORE]
    verdicts = {v: sum(r.verdict == v for r in judged) for v in VERDICT_SCORE}
    return {
        **_counts(results),
        "judged": len(judged),
        "hit_top5": rate(r.hit_top5 for r in done),
        "hit_any": rate(r.hit_any for r in done),
        "doc_hit": rate(r.doc_hit for r in done),
        "cited_hit": rate(r.cited_hit for r in done),
        "correct": rate(r.verdict == "correct" for r in judged),
        "correct_or_partial": rate(r.verdict != "incorrect" for r in judged),
        "answer_score": _mean(VERDICT_SCORE[r.verdict] for r in judged),
        "verdicts": verdicts,
        "grounded": rate(r.grounded for r in done),
    }


def summarize_not_found(results: Sequence[QuestionResult]) -> dict[str, Any]:
    done = [r for r in results if r.ok]
    judged = [r for r in done if r.verdict in ("not_found", "answered")]
    return {
        **_counts(results),
        "judged": len(judged),
        "correct_not_found": rate(r.verdict == "not_found" for r in judged),
        "grounded": rate(r.grounded for r in done),
    }


def summarize(results: Sequence[QuestionResult]) -> dict[str, Any]:
    """Summary block of the report: FinanceBench metrics (overall and per question type),
    not-found metrics, grounded rate, latency, tokens and the estimated cost."""
    financebench = [r for r in results if r.kind == "financebench"]
    not_found = [r for r in results if r.kind == "not_found"]
    done = [r for r in results if r.ok]

    by_type: dict[str, list[QuestionResult]] = {}
    for result in financebench:
        by_type.setdefault(result.type, []).append(result)

    latencies = sorted(r.latency_s for r in done if r.latency_s is not None)
    graph_usage = merge_usage(*(r.usage for r in results))
    judge_usage = merge_usage(*(r.judge_usage for r in results))
    total_usage = merge_usage(graph_usage, judge_usage)
    graph_cost, judge_cost = estimate_cost(graph_usage), estimate_cost(judge_usage)

    return {
        "questions": _counts(results),
        "financebench": summarize_answers(financebench),
        "financebench_by_type": {
            name: summarize_answers(group) for name, group in sorted(by_type.items())
        },
        "not_found": summarize_not_found(not_found),
        "grounded": rate(r.grounded for r in done),
        "latency_s": {
            "mean": _mean(latencies),
            "median": round(statistics.median(latencies), 3) if latencies else None,
            "max": round(latencies[-1], 3) if latencies else None,
        },
        "tool_calls_mean": _mean(float(r.tool_call_count) for r in done),
        "iterations_mean": _mean(float(r.iterations) for r in done if r.iterations is not None),
        "tokens": {"graph": graph_usage, "judge": judge_usage, "total": total_usage},
        "estimated_cost_usd": {
            "graph": graph_cost,
            "judge": judge_cost,
            "total": None
            if graph_cost is None or judge_cost is None
            else round(graph_cost + judge_cost, 4),
        },
    }
