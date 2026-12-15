"""Run the eval set through the real agent graph and score it (SPEC section 9.2).

Usage::

    uv run python -m eval.run [--limit N] [--ids ID ...] [--no-extra] [--mcp-url URL]
                              [--concurrency K] [--out eval/results]

Needs ``ANTHROPIC_API_KEY`` and a running MCP server with the FinanceBench reports indexed
(``MCP_DOCS_URL`` or ``--mcp-url``, locally e.g. ``http://127.0.0.1:8001/mcp``). Costs API credits:
every question runs the full graph (Sonnet + Haiku) plus one judge call (Haiku).

Each question runs in a fresh thread with an in-memory checkpointer. One failing question is
recorded as an error and does not stop the run; transient API/network errors are retried once.
Output: a table per question plus a summary on the console, and the full report as JSON under
``eval/results/<timestamp>.json`` (gitignored).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import subprocess
import sys
import time
import uuid
from collections import Counter
from collections.abc import Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.graph.state import CompiledStateGraph

from eval.data import (
    DEFAULT_EXTRA_PATH,
    DEFAULT_FINANCEBENCH_PATH,
    EVAL_DIR,
    EvalQuestion,
    QuestionFileError,
    load_extra,
    load_financebench,
    select_questions,
    short_id,
)
from eval.judge import Judge
from eval.metrics import TOP_K, QuestionResult, cited_hit, retrieval_hits, summarize
from eval.usage import UsageTracker, merge_usage

logger = logging.getLogger("eval.run")

PROJECT_ROOT = EVAL_DIR.parent
DEFAULT_OUT_DIR = EVAL_DIR / "results"
DEFAULT_CONCURRENCY = 3
DEFAULT_RETRIES = 1
DEFAULT_RETRY_DELAY = 10.0
EVIDENCE_EXCERPT_CHARS = 300

Echo = Callable[[str], None]


# --- errors -------------------------------------------------------------------------------------


def is_transient(exc: BaseException) -> bool:
    """Errors worth one retry: rate limits, overload, 5xx, timeouts and connection problems."""
    import anthropic

    if isinstance(exc, BaseExceptionGroup):
        return any(is_transient(inner) for inner in exc.exceptions)
    if isinstance(exc, anthropic.APIConnectionError | anthropic.RateLimitError):
        return True  # APITimeoutError is an APIConnectionError
    if isinstance(exc, anthropic.APIStatusError):
        return exc.status_code in (408, 409, 429) or exc.status_code >= 500
    if isinstance(exc, httpx.TransportError | TimeoutError | ConnectionError):
        return True
    cause = exc.__cause__ or exc.__context__
    return cause is not None and cause is not exc and is_transient(cause)


def describe_error(exc: BaseException) -> str:
    """`Type: message`, unwrapping exception groups (MCP/anyio wrap errors in TaskGroups)."""
    while isinstance(exc, BaseExceptionGroup) and exc.exceptions:
        exc = exc.exceptions[0]
    return f"{type(exc).__name__}: {exc}"[:1000]


# --- one question -------------------------------------------------------------------------------


def _final_answer(state: dict[str, Any]) -> str:
    messages = state.get("messages") or []
    if messages and isinstance(messages[-1], AIMessage):
        return messages[-1].text
    return state.get("draft") or ""


def _evidence_records(evidence: Sequence[Any]) -> list[dict[str, Any]]:
    records = []
    for n, item in enumerate(evidence, start=1):
        text = " ".join(str(getattr(item, "text", "")).split())
        records.append(
            {
                "n": n,
                "source": item.source,
                "page": item.page,
                "score": round(float(item.score), 4),
                "chunk_id": item.chunk_id,
                "excerpt": text[:EVIDENCE_EXCERPT_CHARS],
            }
        )
    return records


async def evaluate_question(
    question: EvalQuestion,
    graph: CompiledStateGraph,
    judge: Judge,
    *,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
) -> QuestionResult:
    """Run one question through the graph (fresh thread), compute metrics and judge the answer."""
    attempts = 0
    trackers: list[UsageTracker] = []
    while True:
        attempts += 1
        tracker = UsageTracker()
        trackers.append(tracker)
        config = {
            "configurable": {"thread_id": f"eval-{question.id}-{uuid.uuid4().hex[:8]}"},
            "callbacks": [tracker],
            "run_name": f"eval:{question.id}",
        }
        started = time.perf_counter()
        try:
            state = await graph.ainvoke({"messages": [HumanMessage(question.question)]}, config)
            latency = time.perf_counter() - started
            break
        except Exception as exc:
            latency = time.perf_counter() - started
            if attempts <= retries and is_transient(exc):
                logger.warning(
                    "%s: transient error, retrying in %.0fs: %s", question.id, retry_delay, exc
                )
                await asyncio.sleep(retry_delay)
                continue
            logger.warning("%s failed: %s", question.id, describe_error(exc))
            return QuestionResult.for_question(
                question,
                status="error",
                error=describe_error(exc),
                attempts=attempts,
                latency_s=round(latency, 3),
                tool_calls=tracker.tool_calls,
                usage=merge_usage(*(t.as_dict() for t in trackers)),
            )

    answer = _final_answer(state)
    evidence = list(state.get("evidence") or [])
    result = QuestionResult.for_question(
        question,
        attempts=attempts,
        answer=answer,
        route=state.get("route"),
        grounded=state.get("grounded"),
        iterations=state.get("iterations"),
        evidence=_evidence_records(evidence),
        tool_calls=tracker.tool_calls,
        latency_s=round(latency, 3),
        usage=merge_usage(*(t.as_dict() for t in trackers)),
        **retrieval_hits(evidence, question.expected_pages),
        cited_hit=cited_hit(answer, evidence, question.expected_pages),
    )
    await _judge(result, question, judge, retries=retries, retry_delay=retry_delay)
    return result


async def _judge(
    result: QuestionResult,
    question: EvalQuestion,
    judge: Judge,
    *,
    retries: int,
    retry_delay: float,
) -> None:
    """Fill in the verdict. A judge failure is recorded but keeps the graph result."""
    trackers: list[UsageTracker] = []
    for attempt in range(1, retries + 2):
        tracker = UsageTracker()
        trackers.append(tracker)
        try:
            judgement = await judge.grade(question, result.answer or "", {"callbacks": [tracker]})
        except Exception as exc:
            if attempt <= retries and is_transient(exc):
                await asyncio.sleep(retry_delay)
                continue
            result.judge_error = describe_error(exc)
            break
        result.verdict = judgement.verdict
        result.verdict_reason = judgement.reason
        break
    result.judge_usage = merge_usage(*(t.as_dict() for t in trackers))


# --- the whole set ------------------------------------------------------------------------------


async def run_questions(
    questions: Sequence[EvalQuestion],
    graph: CompiledStateGraph,
    judge: Judge,
    *,
    concurrency: int = DEFAULT_CONCURRENCY,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    echo: Echo | None = None,
) -> list[QuestionResult]:
    """Evaluate all questions, at most `concurrency` at a time; results keep the input order."""
    if concurrency < 1:
        raise ValueError("concurrency must be at least 1")
    semaphore = asyncio.Semaphore(concurrency)
    finished = 0

    async def one(question: EvalQuestion) -> QuestionResult:
        nonlocal finished
        async with semaphore:
            try:
                result = await evaluate_question(
                    question, graph, judge, retries=retries, retry_delay=retry_delay
                )
            except Exception as exc:  # safety net: never lose the whole run
                logger.exception("Unexpected error in %s", question.id)
                result = QuestionResult.for_question(
                    question, status="error", error=describe_error(exc)
                )
        finished += 1
        if echo is not None:
            if not result.ok:
                status = "error"
            elif result.verdict is None:
                status = "judge-error"
            else:
                status = result.verdict
            echo(
                f"[{finished:>3}/{len(questions)}] {short_id(result.id):<22} "
                f"{status:<18} {result.latency_s or 0:6.1f}s"
            )
        return result

    return list(await asyncio.gather(*(one(question) for question in questions)))


# --- report -------------------------------------------------------------------------------------


def git_commit() -> dict[str, Any] | None:
    """Current commit hash and whether the working tree has local changes (None without git)."""
    try:
        head = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "status", "--porcelain", "--untracked-files=no"],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return {"commit": head, "dirty": bool(status)}


def observed_top_k(results: Sequence[QuestionResult], default: int) -> dict[str, int]:
    """How often each `top_k` was used in `search_documents` calls (missing = server default)."""
    counts: Counter[int] = Counter()
    for result in results:
        for call in result.tool_calls:
            if call.get("name") == "search_documents":
                counts[int(call.get("args", {}).get("top_k") or default)] += 1
    return {str(k): v for k, v in sorted(counts.items())}


def build_report(
    results: Sequence[QuestionResult], meta: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "meta": dict(meta or {}),
        "summary": summarize(results),
        "questions": [result.to_dict() for result in results],
    }


def write_report(report: dict[str, Any], out_dir: Path, now: datetime | None = None) -> Path:
    """Write the report to `<out_dir>/<timestamp>.json` (never overwrites an existing file)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    stamp = (now or datetime.now()).strftime("%Y%m%d-%H%M%S")
    path = out_dir / f"{stamp}.json"
    n = 1
    while path.exists():
        n += 1
        path = out_dir / f"{stamp}-{n}.json"
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    return path


def _flag(value: bool | None) -> str:
    return "-" if value is None else ("ja" if value else "nein")


def _pct(value: float | None) -> str:
    return f"{'-':>6}" if value is None else f"{value * 100:5.1f}%"


def format_table(results: Sequence[QuestionResult]) -> str:
    header = (
        f"{'ID':<22} {'Typ':<17} {'Hit@5':<5} {'Hit':<5} {'Doc':<5} {'Zit.':<5} "
        f"{'Urteil':<18} {'Belegt':<6} {'Rd':>2} {'Tools':>5} {'Zeit':>7}"
    )
    lines = [header, "-" * len(header)]
    for r in results:
        verdict = r.verdict or ("FEHLER" if not r.ok else "judge-Fehler")
        lines.append(
            f"{short_id(r.id):<22} {r.type[:17]:<17} {_flag(r.hit_top5):<5} {_flag(r.hit_any):<5} "
            f"{_flag(r.doc_hit):<5} {_flag(r.cited_hit):<5} {verdict:<18} "
            f"{_flag(r.grounded):<6} {r.iterations if r.iterations is not None else '-':>2} "
            f"{r.tool_call_count:>5} {(r.latency_s or 0):6.1f}s"
        )
        if not r.ok:
            lines.append(f"{'':<22} -> {r.error}")
    return "\n".join(lines)


def format_summary(summary: dict[str, Any]) -> str:
    fb = summary["financebench"]
    nf = summary["not_found"]
    q = summary["questions"]
    lines = [
        "",
        f"Fragen: {q['n']} (fertig {q['completed']}, Fehler {q['errors']})",
        "",
        f"FinanceBench ({fb['completed']} von {fb['n']}, bewertet {fb['judged']}):",
        f"  Retrieval-Trefferquote@5 (Top-5 nach Score) {_pct(fb['hit_top5'])}",
        f"  Belegseite irgendwo in evidence             {_pct(fb['hit_any'])}",
        f"  Richtiges Dokument gefunden                 {_pct(fb['doc_hit'])}",
        f"  Belegseite zitiert ([n])                    {_pct(fb['cited_hit'])}",
        f"  Antwort korrekt                             {_pct(fb['correct'])}",
        f"  Antwort korrekt oder teilweise              {_pct(fb['correct_or_partial'])}",
        f"  Belegquote (grounded)                       {_pct(fb['grounded'])}",
        "",
        f"    {'Nach Fragetyp':<26} {'n':>4}  "
        + "  ".join(f"{h:>6}" for h in ("Hit@5", "Hit", "Korr.", "Teilw+", "Belegt")),
    ]
    for name, group in summary["financebench_by_type"].items():
        rates = [
            _pct(group[key])
            for key in ("hit_top5", "hit_any", "correct", "correct_or_partial", "grounded")
        ]
        lines.append(f"    {name[:26]:<26} {group['n']:>4}  " + "  ".join(rates))
    latency = summary["latency_s"]
    cost = summary["estimated_cost_usd"]["total"]
    lines += [
        "",
        f"Zusatzfragen ({nf['completed']} von {nf['n']}):",
        f"  Korrektes 'nicht gefunden'                  {_pct(nf['correct_not_found'])}",
        "",
        f"Belegquote gesamt                             {_pct(summary['grounded'])}",
        f"Latenz: Mittel {latency['mean'] or 0:.1f}s, Median {latency['median'] or 0:.1f}s, "
        f"Max {latency['max'] or 0:.1f}s; Tool-Aufrufe im Mittel {summary['tool_calls_mean'] or 0}",
        "Geschätzte Kosten: " + ("unbekannt" if cost is None else f"${cost:.2f}"),
    ]
    return "\n".join(lines)


async def run_eval(
    questions: Sequence[EvalQuestion],
    graph: CompiledStateGraph,
    judge: Judge,
    *,
    out_dir: Path = DEFAULT_OUT_DIR,
    concurrency: int = DEFAULT_CONCURRENCY,
    retries: int = DEFAULT_RETRIES,
    retry_delay: float = DEFAULT_RETRY_DELAY,
    meta: dict[str, Any] | None = None,
    echo: Echo = print,
) -> tuple[dict[str, Any], Path]:
    """Evaluate, print table and summary, write the JSON report. Returns (report, path)."""
    started = datetime.now(UTC)
    t0 = time.perf_counter()
    results = await run_questions(
        questions,
        graph,
        judge,
        concurrency=concurrency,
        retries=retries,
        retry_delay=retry_delay,
        echo=echo,
    )
    meta = dict(meta or {})
    meta.update(
        started_at=started.isoformat(timespec="seconds"),
        duration_s=round(time.perf_counter() - t0, 1),
        concurrency=concurrency,
        search_top_k_used=observed_top_k(results, meta.get("search_top_k_default", TOP_K)),
    )
    report = build_report(results, meta)
    echo("")
    echo(format_table(results))
    echo(format_summary(report["summary"]))
    path = write_report(report, out_dir)
    echo(f"\nBericht: {path}")
    return report, path


# --- CLI ----------------------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="python -m eval.run",
        description=(
            "Run the FinanceBench eval set plus the 'not found' questions through the agent "
            "graph (real Claude + MCP server) and score retrieval, answers and grounding. "
            "Costs API credits."
        ),
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only the first N FinanceBench questions (extra questions are still included).",
    )
    parser.add_argument(
        "--ids",
        nargs="+",
        default=None,
        metavar="ID",
        help="Only these questions (financebench_id_00499, fb_00499, 00499 or an extra id).",
    )
    parser.add_argument(
        "--no-extra", action="store_true", help="Skip the extra 'not found' questions."
    )
    parser.add_argument(
        "--mcp-url", default=None, help="MCP server URL (default: MCP_DOCS_URL from the settings)."
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=DEFAULT_CONCURRENCY,
        help=f"Questions evaluated in parallel (default {DEFAULT_CONCURRENCY}).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_DIR,
        help="Directory for the JSON report (default eval/results).",
    )
    parser.add_argument(
        "--questions",
        type=Path,
        default=DEFAULT_FINANCEBENCH_PATH,
        help="FinanceBench questions (JSONL from scripts/fetch_financebench.py).",
    )
    parser.add_argument(
        "--extra", type=Path, default=DEFAULT_EXTRA_PATH, help="Extra questions (YAML)."
    )
    parser.add_argument(
        "--retry-delay",
        type=float,
        default=DEFAULT_RETRY_DELAY,
        help=f"Seconds before retrying after a transient error (default {DEFAULT_RETRY_DELAY:g}).",
    )
    parser.add_argument("--verbose", action="store_true", help="Log graph details (INFO).")
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 0:
        parser.error("--limit must not be negative")
    if args.concurrency < 1:
        parser.error("--concurrency must be at least 1")
    return args


async def main(args: argparse.Namespace) -> int:
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.checkpoint.memory import InMemorySaver

    from assistant.config import get_settings
    from assistant.graph import build_graph, checkpoint_serde
    from assistant.llm import MissingApiKeyError, get_chat_model, get_fast_chat_model
    from assistant.logging import setup_logging
    from assistant.mcp_server.server import DEFAULT_TOP_K

    settings = get_settings()
    setup_logging("INFO" if args.verbose else "WARNING")

    try:
        financebench = load_financebench(args.questions)
        extra = [] if args.no_extra else load_extra(args.extra)
        questions = select_questions(
            financebench, extra, limit=args.limit, ids=args.ids, include_extra=not args.no_extra
        )
    except QuestionFileError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 2
    if not questions:
        print("Keine Fragen ausgewählt.", file=sys.stderr)
        return 2

    try:
        model, fast_model = get_chat_model(settings), get_fast_chat_model(settings)
        judge_model = get_fast_chat_model(settings)
    except MissingApiKeyError as exc:
        print(f"Fehler: {exc}", file=sys.stderr)
        return 2

    mcp_url = args.mcp_url or settings.mcp_docs_url
    client = MultiServerMCPClient({"docs": {"transport": "streamable_http", "url": mcp_url}})
    try:
        tools = await client.get_tools()
    except Exception as exc:
        reason = describe_error(exc)
        print(f"MCP-Server unter {mcp_url} nicht erreichbar: {reason}", file=sys.stderr)
        return 2
    if "search_documents" not in {tool.name for tool in tools}:
        print(f"MCP-Server unter {mcp_url} bietet kein search_documents.", file=sys.stderr)
        return 2

    graph = build_graph(model, fast_model, tools, InMemorySaver(serde=checkpoint_serde()))
    n_fb = sum(q.kind == "financebench" for q in questions)
    print(
        f"{len(questions)} Fragen ({n_fb} FinanceBench, {len(questions) - n_fb} Zusatz), "
        f"Modelle {settings.claude_model} / {settings.claude_fast_model}, MCP {mcp_url}"
    )
    meta = {
        "git": git_commit(),
        "models": {
            "main": settings.claude_model,
            "fast": settings.claude_fast_model,
            "judge": settings.claude_fast_model,
        },
        "mcp_url": mcp_url,
        "search_top_k_default": DEFAULT_TOP_K,
        # Settings of this process; they describe the index only if the ingestor used the same.
        "chunk_size": settings.chunk_size,
        "chunk_overlap": settings.chunk_overlap,
        "embedding_model": settings.embedding_model,
        "selection": {
            "limit": args.limit,
            "ids": args.ids,
            "include_extra": not args.no_extra,
            "financebench": n_fb,
            "extra": len(questions) - n_fb,
        },
    }
    report, _ = await run_eval(
        questions,
        graph,
        Judge(judge_model),
        out_dir=args.out,
        concurrency=args.concurrency,
        retry_delay=args.retry_delay,
        meta=meta,
    )
    return 1 if report["summary"]["questions"]["completed"] == 0 else 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(parse_args())))
