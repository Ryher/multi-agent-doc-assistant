"""Eval harness end to end with fake models and a fake search tool (no network, no API key)."""

import json
from pathlib import Path

import httpx
import pytest

# `eval` is a top-level package next to `src/`; make the project root importable for pytest.
from graph_fakes import FakeSearch, ScriptedChatModel, hit, tool_calls
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import InMemorySaver

from assistant.graph import Grade, RouteDecision, build_graph, checkpoint_serde
from eval.data import EvalQuestion, ExpectedPage, parse_financebench
from eval.judge import Judge
from eval.run import (
    evaluate_question,
    is_transient,
    parse_args,
    run_eval,
    write_report,
)

RESEARCH = RouteDecision(reason="needs documents", route="research")
OK = Grade(grounded=True, unsupported_claims=[], suggested_query=None)

FB_RECORD = {
    "financebench_id": "financebench_id_00001",
    "company": "ACME",
    "doc_name": "ACME_2022_10K",
    "question_type": "metrics-generated",
    "question_reasoning": "Information extraction",
    "question": "What was ACME's FY2022 revenue?",
    "answer": "$5.0 billion",
    "justification": "",
    "source": "ACME_2022_10K.pdf",
    "evidence": [
        {
            "doc_name": "ACME_2022_10K",
            "source": "ACME_2022_10K.pdf",
            "evidence_page_num": 41,
            "page": 42,
            "evidence_text": "Revenue 5,000",
        }
    ],
}
NOT_FOUND = EvalQuestion(
    id="extra_unknown", question="What was NVIDIA's revenue?", kind="not_found"
)


def answer_with_usage(text: str) -> AIMessage:
    return AIMessage(
        content=text,
        usage_metadata={"input_tokens": 1000, "output_tokens": 100, "total_tokens": 1100},
        response_metadata={"model_name": "claude-sonnet-5-5"},
    )


async def test_run_eval_end_to_end_writes_report(tmp_path: Path):
    search = FakeSearch(
        {
            "ACME revenue 2022": [
                hit("c1", 0.9, page=42, text="Revenue was $5,000 million in 2022."),
                hit("c2", 0.4, page=7),
            ],
            "NVIDIA revenue": [],
        }
    )
    model = ScriptedChatModel(
        responses=[
            # question 1: research (search, then stop), answer
            tool_calls("ACME revenue 2022"),
            "Found it.",
            answer_with_usage("ACME's revenue was $5bn [1]."),
            # question 2: research finds nothing, answer says so
            tool_calls("NVIDIA revenue"),
            "Nothing found.",
            "The documents do not contain NVIDIA's revenue.",
        ]
    )
    fast = ScriptedChatModel(structured={"RouteDecision": [RESEARCH, RESEARCH], "Grade": [OK, OK]})
    judge_model = ScriptedChatModel(
        structured={
            "AnswerJudgement": [{"reason": "Same value.", "verdict": "correct"}],
            "NotFoundJudgement": [{"reason": "Says not found.", "verdict": "not_found"}],
        }
    )
    graph = build_graph(model, fast, [search.as_tool()], InMemorySaver(serde=checkpoint_serde()))
    questions = [*parse_financebench([json.dumps(FB_RECORD)]), NOT_FOUND]
    printed: list[str] = []

    report, path = await run_eval(
        questions,
        graph,
        Judge(judge_model),
        out_dir=tmp_path / "results",
        concurrency=1,  # scripted fakes reply in order
        retry_delay=0,
        meta={"models": {"main": "fake"}},
        echo=printed.append,
    )

    assert path.parent == tmp_path / "results"
    assert json.loads(path.read_text(encoding="utf-8")) == report
    assert report["meta"]["models"] == {"main": "fake"}
    assert report["meta"]["search_top_k_used"] == {"5": 2}

    fb, nf = report["questions"]
    assert fb["status"] == "ok" and fb["route"] == "research"
    assert fb["answer"] == "ACME's revenue was $5bn [1]."
    assert (fb["hit_top5"], fb["hit_any"], fb["doc_hit"], fb["cited_hit"]) == (
        True,
        True,
        True,
        True,
    )
    assert fb["verdict"] == "correct" and fb["grounded"] is True and fb["iterations"] == 1
    assert [e["page"] for e in fb["evidence"]] == [42, 7]
    assert fb["tool_calls"] == [
        {"name": "search_documents", "args": {"query": "ACME revenue 2022"}}
    ]
    assert fb["usage"] == {
        "claude-sonnet-5-5": {
            "input_tokens": 1000,
            "output_tokens": 100,
            "cache_read_tokens": 0,
            "cache_creation_tokens": 0,
        }
    }
    assert fb["expected_pages"] == [{"source": "ACME_2022_10K.pdf", "page": 42}]

    assert nf["kind"] == "not_found" and nf["verdict"] == "not_found"
    assert nf["evidence"] == [] and nf["hit_top5"] is None

    summary = report["summary"]
    assert summary["financebench"]["hit_top5"] == 1.0
    assert summary["financebench"]["correct"] == 1.0
    assert summary["not_found"]["correct_not_found"] == 1.0
    assert summary["grounded"] == 1.0
    assert summary["estimated_cost_usd"]["graph"] == pytest.approx(0.003)

    console = "\n".join(printed)
    assert "fb_00001" in console and "extra_unknown" in console
    assert "Retrieval-Trefferquote@5" in console and "metrics-generated" in console


class FlakyGraph:
    """Stands in for the compiled graph: raises the given errors first, then returns `state`."""

    def __init__(self, errors: list[Exception], state: dict) -> None:
        self.errors = list(errors)
        self.state = state
        self.calls = 0

    async def ainvoke(self, inputs, config):
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)
        return self.state


def not_found_judge() -> Judge:
    return Judge(
        ScriptedChatModel(
            structured={"NotFoundJudgement": [{"reason": "ok", "verdict": "not_found"}]}
        )
    )


async def test_transient_error_is_retried_once():
    graph = FlakyGraph(
        [httpx.ConnectError("connection refused")],
        {"messages": [AIMessage("Not found.")], "evidence": [], "grounded": True, "iterations": 1},
    )

    result = await evaluate_question(NOT_FOUND, graph, not_found_judge(), retry_delay=0)

    assert graph.calls == 2
    assert result.ok and result.attempts == 2
    assert result.answer == "Not found." and result.verdict == "not_found"


async def test_failing_question_is_recorded_and_does_not_stop_the_run(tmp_path: Path):
    graph = FlakyGraph(
        [ValueError("broken"), httpx.ConnectError("x"), httpx.ConnectError("y")],
        {"messages": [AIMessage("Not found.")], "evidence": [], "grounded": True, "iterations": 1},
    )
    other = EvalQuestion(id="extra_other", question="?", kind="not_found")
    third = EvalQuestion(id="extra_third", question="?", kind="not_found")
    judge = Judge(
        ScriptedChatModel(
            structured={"NotFoundJudgement": [{"reason": "ok", "verdict": "not_found"}]}
        )
    )

    report, _ = await run_eval(
        [NOT_FOUND, other, third],
        graph,
        judge,
        out_dir=tmp_path,
        concurrency=1,
        retry_delay=0,
        echo=lambda _: None,
    )

    first, second, last = report["questions"]
    assert first["status"] == "error" and "ValueError: broken" in first["error"]
    assert first["attempts"] == 1  # not transient: no retry
    assert second["status"] == "error" and second["attempts"] == 2  # retried once, then gave up
    assert last["status"] == "ok" and last["verdict"] == "not_found"
    assert report["summary"]["questions"] == {"n": 3, "completed": 1, "errors": 2}


async def test_judge_failure_keeps_graph_result():
    graph = FlakyGraph(
        [], {"messages": [AIMessage("Not found.")], "evidence": [], "grounded": True}
    )
    judge = Judge(ScriptedChatModel(structured={}))  # no scripted verdict -> AssertionError

    result = await evaluate_question(NOT_FOUND, graph, judge, retry_delay=0)

    assert result.ok and result.answer == "Not found."
    assert result.verdict is None and "AssertionError" in result.judge_error


def test_is_transient():
    assert is_transient(httpx.ConnectError("x"))
    assert is_transient(TimeoutError())
    assert is_transient(ExceptionGroup("g", [ValueError("a"), httpx.ReadTimeout("t")]))
    assert not is_transient(ValueError("bad"))
    try:
        raise RuntimeError("wrapped") from httpx.ConnectError("x")
    except RuntimeError as exc:
        assert is_transient(exc)


def test_write_report_never_overwrites(tmp_path: Path):
    from datetime import datetime

    now = datetime(2026, 12, 15, 13, 0, 0)
    first = write_report({"a": 1}, tmp_path, now)
    second = write_report({"a": 2}, tmp_path, now)

    assert first.name == "20261215-130000.json"
    assert second.name == "20261215-130000-2.json"
    assert json.loads(first.read_text(encoding="utf-8")) == {"a": 1}


def test_parse_args_defaults_and_validation():
    args = parse_args(["--limit", "5", "--ids", "fb_00499", "00222"])
    assert args.limit == 5 and args.ids == ["fb_00499", "00222"]
    assert args.concurrency == 3 and not args.no_extra
    with pytest.raises(SystemExit):
        parse_args(["--concurrency", "0"])
    with pytest.raises(SystemExit):
        parse_args(["--limit", "-1"])


def test_expected_page_matches_dataset_page_plus_one():
    (question,) = parse_financebench([json.dumps(FB_RECORD)])
    assert question.expected_pages == (ExpectedPage("ACME_2022_10K.pdf", 42),)
