"""Eval harness, pure parts: loading, selection, hit matching, aggregation, judge parsing."""

import json

import pytest

# `eval` is a top-level package next to `src/`; make the project root importable for pytest.
from graph_fakes import ScriptedChatModel

from assistant.graph import Evidence
from eval.data import (
    DEFAULT_EXTRA_PATH,
    ExpectedPage,
    QuestionFileError,
    load_extra,
    matches_id,
    parse_financebench,
    select_questions,
)
from eval.judge import AnswerJudgement, Judge, NotFoundJudgement
from eval.metrics import (
    QuestionResult,
    cited_hit,
    cited_numbers,
    normalize_source,
    retrieval_hits,
    summarize,
)
from eval.usage import estimate_cost, merge_usage


def record(qid: str, doc: str = "ACME_2022_10K", qtype: str = "metrics-generated", **extra):
    base = {
        "financebench_id": qid,
        "company": "ACME",
        "doc_name": doc,
        "question_type": qtype,
        "question_reasoning": "Information extraction",
        "question": f"Question {qid}?",
        "answer": f"Answer {qid}.",
        "justification": "",
        "source": f"{doc}.pdf",
        "evidence": [
            {
                "doc_name": doc,
                "source": f"{doc}.pdf",
                "evidence_page_num": 41,
                "page": 42,
                "evidence_text": "...",
            }
        ],
    }
    base.update(extra)
    return base


def jsonl(*records) -> list[str]:
    return [json.dumps(r) for r in records] + [""]


def ev(source: str, page: int, score: float, chunk: str | None = None) -> Evidence:
    return Evidence(
        chunk_id=chunk or f"{source}:{page}:{score}",
        source=source,
        page=page,
        text="t",
        score=score,
    )


# --- loading and selection ----------------------------------------------------------------------


def test_parse_financebench_reads_pages_and_converts_dataset_pages():
    only_dataset_page = record(
        "financebench_id_00002",
        evidence=[{"doc_name": "ACME_2022_10K", "evidence_page_num": 0}],
    )
    questions = parse_financebench(jsonl(record("financebench_id_00001"), only_dataset_page))

    assert [q.id for q in questions] == ["financebench_id_00001", "financebench_id_00002"]
    first, second = questions
    assert first.kind == "financebench"
    assert first.reference_answer == "Answer financebench_id_00001."
    assert first.source == "ACME_2022_10K.pdf"
    assert first.expected_pages == (ExpectedPage("ACME_2022_10K.pdf", 42),)
    assert first.justification is None  # empty string -> None
    # 0-based dataset page 0 is our page 1; doc_name gets the .pdf suffix.
    assert second.expected_pages == (ExpectedPage("ACME_2022_10K.pdf", 1),)


def test_parse_financebench_rejects_bad_lines():
    with pytest.raises(QuestionFileError, match="line 1"):
        parse_financebench(["{not json"])
    with pytest.raises(QuestionFileError, match="question"):
        parse_financebench([json.dumps({"financebench_id": "x"})])


def test_checked_in_extra_questions_are_not_found_questions():
    extra = load_extra(DEFAULT_EXTRA_PATH)

    assert len(extra) == 3
    assert all(q.kind == "not_found" and q.type_label == "not-found" for q in extra)
    assert len({q.id for q in extra}) == 3


def test_select_limit_applies_to_financebench_only():
    fb = parse_financebench(jsonl(*(record(f"financebench_id_0000{i}") for i in range(1, 5))))
    extra = load_extra(DEFAULT_EXTRA_PATH)

    selected = select_questions(fb, extra, limit=2)
    assert [q.id for q in selected[:2]] == ["financebench_id_00001", "financebench_id_00002"]
    assert len(selected) == 2 + len(extra)

    assert len(select_questions(fb, extra, limit=2, include_extra=False)) == 2
    assert len(select_questions(fb, extra, limit=0)) == len(extra)


def test_select_by_ids_accepts_short_forms_and_filters_extras():
    fb = parse_financebench(jsonl(*(record(f"financebench_id_0000{i}") for i in range(1, 5))))
    extra = load_extra(DEFAULT_EXTRA_PATH)

    selected = select_questions(fb, extra, ids=["fb_00003", "00001", extra[0].id])

    assert [q.id for q in selected] == [
        "financebench_id_00001",
        "financebench_id_00003",
        extra[0].id,
    ]
    with pytest.raises(QuestionFileError, match="nope"):
        select_questions(fb, extra, ids=["nope"])


def test_matches_id():
    assert matches_id("financebench_id_00499", "financebench_id_00499")
    assert matches_id("financebench_id_00499", "fb_00499")
    assert matches_id("financebench_id_00499", "00499")
    assert not matches_id("financebench_id_00499", "0049")
    assert not matches_id("financebench_id_00499", "fb_")


# --- retrieval metrics --------------------------------------------------------------------------


def test_normalize_source():
    assert normalize_source("3M_2022_10K") == "3m_2022_10k.pdf"
    assert normalize_source("data/docs/3M_2022_10K.PDF") == "3m_2022_10k.pdf"
    assert normalize_source("C:\\docs\\3M_2022_10K.pdf") == "3m_2022_10k.pdf"


def test_hit_in_top5_any_and_doc():
    expected = [ExpectedPage("ACME_2022_10K.pdf", 42)]
    # Expected page is the 6th best item: found somewhere, but not in the 5 best-scored.
    evidence = [ev("ACME_2022_10K.pdf", p, 0.9 - p / 100) for p in range(1, 6)]
    evidence.append(ev("acme_2022_10k.PDF", 42, 0.5))

    assert retrieval_hits(evidence, expected) == {
        "hit_any": True,
        "hit_top5": False,
        "doc_hit": True,
    }
    # Evidence order does not matter for the top 5: it is ranked by score.
    best_last = [*evidence[:5], ev("ACME_2022_10K.pdf", 42, 0.99)]
    assert retrieval_hits(best_last, expected)["hit_top5"] is True


def test_off_by_one_page_is_no_hit_but_right_document():
    expected = [ExpectedPage("ACME_2022_10K.pdf", 42)]
    # Page 41 is the dataset's 0-based number of the same page: must not count.
    assert retrieval_hits([ev("ACME_2022_10K.pdf", 41, 0.9)], expected) == {
        "hit_any": False,
        "hit_top5": False,
        "doc_hit": True,
    }
    assert retrieval_hits([ev("OTHER.pdf", 42, 0.9)], expected)["doc_hit"] is False
    assert retrieval_hits([], expected) == {"hit_any": False, "hit_top5": False, "doc_hit": False}
    assert retrieval_hits([ev("x.pdf", 1, 0.5)], []) == {
        "hit_any": None,
        "hit_top5": None,
        "doc_hit": None,
    }


def test_hits_accept_dicts():
    expected = [ExpectedPage("ACME_2022_10K.pdf", 42)]
    evidence = [{"source": "ACME_2022_10K.pdf", "page": 42, "score": 0.3}]
    assert retrieval_hits(evidence, expected)["hit_top5"] is True


def test_cited_numbers_and_cited_hit():
    assert cited_numbers("A [1] and B [2, 3][5]; not [x] or [].") == {1, 2, 3, 5}
    expected = [ExpectedPage("ACME_2022_10K.pdf", 42)]
    evidence = [ev("ACME_2022_10K.pdf", 7, 0.9), ev("ACME_2022_10K.pdf", 42, 0.8)]

    assert cited_hit("Revenue was $5bn [2].", evidence, expected) is True
    assert cited_hit("Revenue was $5bn [1].", evidence, expected) is False
    assert cited_hit("Out of range [9].", evidence, expected) is False
    assert cited_hit("x [1]", evidence, []) is None


# --- aggregation --------------------------------------------------------------------------------


def result(qid: str, qtype: str, **values) -> QuestionResult:
    kind = "not_found" if qtype == "not-found" else "financebench"
    return QuestionResult(id=qid, kind=kind, type=qtype, question="?", **values)


def test_summary_overall_and_by_type():
    results = [
        result(
            "a", "metrics-generated", hit_top5=True, hit_any=True, doc_hit=True,
            verdict="correct", grounded=True, latency_s=10.0, iterations=1,
        ),
        result(
            "b", "metrics-generated", hit_top5=False, hit_any=True, doc_hit=True,
            verdict="partially_correct", grounded=False, latency_s=20.0, iterations=2,
        ),
        result(
            "c", "domain-relevant", hit_top5=False, hit_any=False, doc_hit=False,
            verdict="incorrect", grounded=True, latency_s=30.0, iterations=1,
        ),
        result("d", "domain-relevant", status="error", error="boom"),
        result("e", "domain-relevant", hit_top5=True, hit_any=True, doc_hit=True,
               grounded=True, judge_error="judge down"),
        result("x1", "not-found", verdict="not_found", grounded=True, latency_s=5.0),
        result("x2", "not-found", verdict="answered", grounded=False, latency_s=5.0),
    ]  # fmt: skip

    summary = summarize(results)

    assert summary["questions"] == {"n": 7, "completed": 6, "errors": 1}
    fb = summary["financebench"]
    assert (fb["n"], fb["completed"], fb["errors"], fb["judged"]) == (5, 4, 1, 3)
    assert fb["hit_top5"] == 0.5  # a, e of a, b, c, e (errors are excluded)
    assert fb["hit_any"] == 0.75
    assert fb["correct"] == pytest.approx(1 / 3, abs=1e-4)
    assert fb["correct_or_partial"] == pytest.approx(2 / 3, abs=1e-4)
    assert fb["answer_score"] == 0.5
    assert fb["verdicts"] == {"correct": 1, "partially_correct": 1, "incorrect": 1}
    assert fb["grounded"] == 0.75

    by_type = summary["financebench_by_type"]
    assert set(by_type) == {"domain-relevant", "metrics-generated"}
    assert by_type["metrics-generated"]["hit_top5"] == 0.5
    assert by_type["metrics-generated"]["correct"] == 0.5
    assert by_type["domain-relevant"]["n"] == 3
    assert by_type["domain-relevant"]["errors"] == 1
    assert by_type["domain-relevant"]["correct"] == 0.0

    nf = summary["not_found"]
    assert nf["n"] == 2 and nf["correct_not_found"] == 0.5
    assert summary["grounded"] == pytest.approx(4 / 6, abs=1e-4)
    assert summary["latency_s"] == {"mean": 14.0, "median": 10.0, "max": 30.0}


def test_summary_of_nothing_has_no_rates():
    summary = summarize([])
    assert summary["financebench"]["hit_top5"] is None
    assert summary["not_found"]["correct_not_found"] is None
    assert summary["estimated_cost_usd"]["total"] == 0.0


def test_usage_merge_and_cost():
    usage = merge_usage(
        {"claude-sonnet-5-5": {"input_tokens": 1_000_000, "output_tokens": 100_000}},
        {"claude-haiku-5-5": {"input_tokens": 2_000_000, "output_tokens": 0}},
        {"claude-sonnet-5-5": {"input_tokens": 0, "output_tokens": 100_000}},
    )
    assert usage["claude-sonnet-5-5"]["output_tokens"] == 200_000
    assert estimate_cost(usage) == pytest.approx(2.0 + 2.0 + 0.2)
    assert estimate_cost({"some-other-model": {"input_tokens": 1, "output_tokens": 1}}) is None


# --- judge --------------------------------------------------------------------------------------


async def test_judge_answer_parses_structured_output_and_builds_prompt():
    fast = ScriptedChatModel(
        structured={
            "AnswerJudgement": [{"reason": "Same value, rounded.", "verdict": "correct"}],
        }
    )
    question = parse_financebench(
        jsonl(record("financebench_id_00001", answer="$1,577 million", justification="CapEx"))
    )[0]

    judgement = await Judge(fast).grade(question, "Capital expenditure was $1.58 billion [1].")

    assert isinstance(judgement, AnswerJudgement)
    assert judgement.verdict == "correct"
    (call,) = fast.structured_calls["AnswerJudgement"]
    prompt = call[-1].content
    assert "$1,577 million" in prompt
    assert "$1.58 billion" in prompt
    assert "<reference_justification>" in prompt and "CapEx" in prompt
    assert "rounding" in call[0].content  # system prompt tolerates number formats


async def test_judge_not_found_uses_its_own_verdict():
    fast = ScriptedChatModel(
        structured={
            "NotFoundJudgement": [
                NotFoundJudgement(reason="Says it is not in the documents.", verdict="not_found")
            ]
        }
    )
    question = load_extra(DEFAULT_EXTRA_PATH)[0]

    judgement = await Judge(fast).grade(question, "Dazu enthalten die Dokumente nichts.")

    assert judgement.verdict == "not_found"
    assert "AnswerJudgement" not in fast.structured_calls
    assert question.question in fast.structured_calls["NotFoundJudgement"][0][-1].content


async def test_judge_rejects_unknown_verdict():
    fast = ScriptedChatModel(structured={"AnswerJudgement": [{"reason": "?", "verdict": "maybe"}]})
    question = parse_financebench(jsonl(record("financebench_id_00001")))[0]

    with pytest.raises(ValueError):
        await Judge(fast).grade(question, "x")
