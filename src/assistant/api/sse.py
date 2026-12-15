"""Turn one graph run into Server-Sent Events (SPEC section 7.2).

Event mapping (LangGraph `astream_events`, version v2):

- node start (`on_chain_start` of a graph node)        -> `status {node, message}`
- `on_chat_model_stream` inside the `answer` node      -> `token {text}`
  (research and grader also call models; their output is not part of the answer)
- grader node ends with `grade.grounded == False` and without a final message
  (i.e. another research round follows)                -> `retry {reason}`
- after the run: evidence of the final state           -> `sources [{n, source, page, text}]`
- after the run                                        -> `done {thread_id, grounded}`
- any exception                                        -> `error {message}`, then the stream ends

`stream_until_disconnect` runs the event source in its own task, sends keep-alive comments while
the agents work silently and cancels the run when the client goes away.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.graph.state import CompiledStateGraph

from assistant.graph import Grade, numbered_sources
from assistant.graph.builder import ANSWER, GRADER, NODE_NAMES, RESEARCH, ROUTER

logger = logging.getLogger(__name__)

STATUS_MESSAGES = {
    ROUTER: "Analysiere Frage …",
    RESEARCH: "Durchsuche Dokumente …",
    ANSWER: "Formuliere Antwort …",
    GRADER: "Prüfe Antwort …",
}
RESEARCH_AGAIN_MESSAGE = "Suche weitere Belege …"
RETRY_REASON = "Nicht alle Aussagen sind durch die Dokumente belegt."
ERROR_MESSAGE = (
    "Die Anfrage konnte nicht bearbeitet werden ({error}). Details stehen im Server-Log."
)
BUSY_MESSAGE = "Für dieses Gespräch läuft bereits eine Anfrage. Bitte warten, bis sie fertig ist."

KEEPALIVE = ": keep-alive\n\n"
SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",  # tell reverse proxies (nginx) not to buffer the stream
}


def format_sse(event: str, data: Any) -> str:
    """One SSE event: `event:` line, a single `data:` line with compact JSON, blank line.

    `json.dumps` escapes newlines inside strings, so the payload always fits on one line.
    """
    payload = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return f"event: {event}\ndata: {payload}\n\n"


def _is_node_event(event: dict[str, Any]) -> bool:
    """True for the start/end events of a graph node itself (not of runnables inside it)."""
    name = event.get("name")
    return (
        name in NODE_NAMES
        and event.get("metadata", {}).get("langgraph_node") == name
        and any(tag.startswith("graph:step:") for tag in event.get("tags", []))
    )


def _chunk_text(chunk: Any) -> str:
    """Text of a streamed message chunk (Claude sends content blocks; `.text` joins them)."""
    if chunk is None:
        return ""
    text = getattr(chunk, "text", "")
    return text if isinstance(text, str) else ""


def retry_reason(update: Any) -> str | None:
    """Reason for a `retry` event if this grader update rejects the draft and the loop goes on.

    The grader writes the final answer into `messages` when the turn ends (accepted, or the retry
    budget is used up); without `messages` and with `grounded == False` another round follows.
    """
    if not isinstance(update, dict) or "messages" in update:
        return None
    grade = update.get("grade")
    if isinstance(grade, dict):
        grade = Grade.model_validate(grade)
    if not isinstance(grade, Grade) or grade.grounded:
        return None
    claims = [claim.strip() for claim in grade.unsupported_claims if claim.strip()]
    if not claims:
        return RETRY_REASON
    return f"{RETRY_REASON} Nicht belegt: " + "; ".join(claims)


async def graph_events(
    graph: CompiledStateGraph, message: str, thread_id: str
) -> AsyncIterator[str]:
    """Run one turn of `graph` in thread `thread_id` and yield it as SSE strings.

    Exceptions end the stream with an `error` event; cancellation propagates (and cancels the run).
    """
    config = {"configurable": {"thread_id": thread_id}}
    started = time.perf_counter()
    retried = False
    try:
        async for event in graph.astream_events(
            {"messages": [HumanMessage(message)]}, config, version="v2"
        ):
            kind = event["event"]
            if kind == "on_chat_model_stream":
                if event.get("metadata", {}).get("langgraph_node") == ANSWER:
                    text = _chunk_text(event.get("data", {}).get("chunk"))
                    if text:
                        yield format_sse("token", {"text": text})
            elif _is_node_event(event):
                node = event["name"]
                if kind == "on_chain_start":
                    status = STATUS_MESSAGES[node]
                    if node == RESEARCH and retried:
                        status = RESEARCH_AGAIN_MESSAGE
                    yield format_sse("status", {"node": node, "message": status})
                elif kind == "on_chain_end" and node == GRADER:
                    reason = retry_reason(event.get("data", {}).get("output"))
                    if reason is not None:
                        retried = True
                        yield format_sse("retry", {"reason": reason})

        values = (await graph.aget_state(config)).values
        sources = numbered_sources(values.get("evidence") or [])
        if sources:
            yield format_sse("sources", sources)
        grounded = values.get("grounded")
        if grounded is None:
            logger.warning("Thread %s: run ended without a grounded verdict", thread_id)
        logger.info(
            "Thread %s: turn done in %.1f s (route=%s, rounds=%s, grounded=%s)",
            thread_id,
            time.perf_counter() - started,
            values.get("route"),
            values.get("iterations"),
            grounded,
        )
        yield format_sse("done", {"thread_id": thread_id, "grounded": bool(grounded)})
    except Exception as exc:
        logger.exception("Thread %s: graph run failed", thread_id)
        yield format_sse("error", {"message": ERROR_MESSAGE.format(error=type(exc).__name__)})


async def stream_until_disconnect(
    source: AsyncIterator[str],
    is_disconnected: Callable[[], Awaitable[bool]],
    *,
    poll_seconds: float = 1.0,
    keepalive_seconds: float = 15.0,
) -> AsyncIterator[str]:
    """Relay `source`, with keep-alive comments, and cancel it when the client disconnects.

    `source` runs in its own task, so a long silent step (research, grading) neither blocks the
    disconnect check nor the keep-alives. Without this, a closed browser tab would only be
    noticed at the next write and the graph would keep spending tokens until then.
    """
    queue: asyncio.Queue[str | None] = asyncio.Queue()

    async def pump() -> None:
        try:
            async with contextlib.aclosing(source) as items:  # type: ignore[type-var]
                async for item in items:
                    queue.put_nowait(item)
        finally:
            queue.put_nowait(None)

    task = asyncio.create_task(pump())
    idle = 0.0
    try:
        while True:
            try:
                item = await asyncio.wait_for(queue.get(), poll_seconds)
            except TimeoutError:
                if await is_disconnected():
                    logger.info("Client disconnected")
                    return
                idle += poll_seconds
                if idle >= keepalive_seconds:
                    idle = 0.0
                    yield KEEPALIVE
                continue
            if item is None:
                break
            idle = 0.0
            yield item
        await task  # surfaces unexpected errors of the pump
    finally:
        if not task.done():
            # Client gone: noticed by the poll above, or Starlette cancelled the response.
            logger.info("SSE stream closed early; cancelling the graph run")
            task.cancel()
            # asyncio.wait does not raise the task's CancelledError, but still lets a
            # cancellation of *this* generator propagate.
            await asyncio.wait({task})
