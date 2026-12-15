"""Research node: a tool-calling loop over the injected (MCP) tools that collects evidence."""

import asyncio
import json
import logging
from collections.abc import Awaitable, Callable, Iterable, Sequence
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.messages.tool import ToolCall
from langchain_core.tools import BaseTool
from pydantic import ValidationError

from assistant.graph.nodes._util import conversation_for_prompt, last_user_text
from assistant.graph.prompts import (
    RESEARCH_MUST_SEARCH,
    RESEARCH_RETRY,
    RESEARCH_SYSTEM,
    TOOL_FAILED,
    TOOL_UNKNOWN,
    format_claims,
)
from assistant.graph.state import AgentState, Evidence

logger = logging.getLogger(__name__)

# SPEC section 4.2: at most three tool calls per research round (enforced here, not by the model).
MAX_TOOL_CALLS = 3
SEARCH_TOOL = "search_documents"

ResearchNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


# --- tool result normalization ------------------------------------------------------------------


def evidence_from_tool_result(result: Any) -> list[Evidence]:
    """Extract search hits from whatever a tool returned.

    Handles the shapes seen in practice: a `ToolMessage` (with an optional MCP artifact holding
    `structured_content`), a `(content, artifact)` tuple, a JSON string, a list of content blocks
    (`{"type": "text", "text": "<json>"}`, one per hit or one for the whole list), plain dicts or
    lists of dicts, and `{"result": [...]}` wrappers. Anything that is not a hit with
    `chunk_id`/`source`/`page`/`text`/`score` is ignored (e.g. `list_documents` output).
    """
    hits: list[Evidence] = []
    _collect(result, hits)
    return hits


def _collect(value: Any, hits: list[Evidence]) -> None:
    if value is None:
        return
    if isinstance(value, ToolMessage):
        before = len(hits)
        _collect(value.artifact, hits)
        if len(hits) == before:  # structured content wins; avoid counting hits twice
            _collect(value.content, hits)
        return
    if isinstance(value, Evidence):
        hits.append(value)
        return
    if isinstance(value, tuple) and len(value) == 2:
        content, artifact = value
        before = len(hits)
        _collect(artifact, hits)
        if len(hits) == before:
            _collect(content, hits)
        return
    if isinstance(value, str | bytes):
        try:
            parsed = json.loads(value)
        except (ValueError, TypeError):
            return
        _collect(parsed, hits)
        return
    if isinstance(value, dict):
        if "chunk_id" in value:
            try:
                hits.append(Evidence.model_validate(value))
            except ValidationError:
                logger.warning("Ignoring malformed search hit: %r", value)
            return
        if value.get("type") == "text" and "text" in value:
            _collect(value["text"], hits)
            return
        for key in ("structured_content", "structuredContent", "result", "results", "content"):
            if key in value:
                _collect(value[key], hits)
                return
        return
    if isinstance(value, list):
        for item in value:
            _collect(item, hits)


def merge_evidence(existing: Iterable[Evidence], new: Iterable[Evidence]) -> list[Evidence]:
    """Deduplicate by `chunk_id`, keeping the best score; sorted by score (best first)."""
    best: dict[str, Evidence] = {}
    for item in [*existing, *new]:
        current = best.get(item.chunk_id)
        if current is None or item.score > current.score:
            best[item.chunk_id] = item
    return sorted(best.values(), key=lambda item: item.score, reverse=True)


# --- node ---------------------------------------------------------------------------------------


def make_research_node(
    model: BaseChatModel,
    tools: Sequence[BaseTool],
    *,
    max_tool_calls: int = MAX_TOOL_CALLS,
) -> ResearchNode:
    """Build the research node. `tools` are the MCP tools (or fakes in tests)."""
    tools_by_name = {tool.name: tool for tool in tools}
    model_with_tools = model.bind_tools(list(tools))
    system = SystemMessage(RESEARCH_SYSTEM.format(max_tool_calls=max_tool_calls))

    async def run_tool(call: ToolCall) -> ToolMessage:
        tool = tools_by_name.get(call["name"])
        if tool is None:
            return ToolMessage(
                TOOL_UNKNOWN.format(name=call["name"], available=", ".join(tools_by_name)),
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        try:
            # Invoking with the full tool call returns a ToolMessage (content + artifact).
            result = await tool.ainvoke({**call, "type": "tool_call"})
        except Exception as exc:  # a failing search must not end the turn
            logger.warning("Tool %s failed: %s", call["name"], exc)
            return ToolMessage(
                TOOL_FAILED.format(error=exc),
                tool_call_id=call["id"],
                name=call["name"],
                status="error",
            )
        if isinstance(result, ToolMessage):
            return result
        return ToolMessage(
            result if isinstance(result, str) else json.dumps(result, default=str),
            tool_call_id=call["id"],
            name=call["name"],
            artifact=result,
        )

    async def research(state: AgentState) -> dict[str, Any]:
        messages: list[BaseMessage] = [system, *conversation_for_prompt(state["messages"])]
        grade = state.get("grade")
        if grade is not None and not grade.grounded:
            messages.append(
                HumanMessage(
                    RESEARCH_RETRY.format(
                        unsupported_claims=format_claims(grade.unsupported_claims),
                        suggested_query=grade.suggested_query or "(none)",
                    )
                )
            )

        found: list[Evidence] = []
        calls_made = 0
        searched = False  # did search_documents run at least once in this round?
        reprompted = False

        async def execute(calls: list[ToolCall]) -> list[ToolMessage]:
            nonlocal calls_made, searched
            calls_made += len(calls)
            searched = searched or any(call["name"] == SEARCH_TOOL for call in calls)
            results = await asyncio.gather(*(run_tool(call) for call in calls))
            for call, tool_message in zip(calls, results, strict=True):
                hits = evidence_from_tool_result(tool_message)
                logger.info("Tool %s(%s): %d hits", call["name"], call["args"], len(hits))
                found.extend(hits)
            return list(results)

        while calls_made < max_tool_calls:
            response = await model_with_tools.ainvoke(messages)
            if not isinstance(response, AIMessage) or not response.tool_calls:
                # The router decided documents are needed: insist on one search, once.
                if searched or reprompted or SEARCH_TOOL not in tools_by_name:
                    break
                reprompted = True
                logger.info("Research model stopped without searching; re-prompting")
                if isinstance(response, AIMessage) and response.text.strip():
                    messages.append(response)  # empty assistant turns are rejected by the API
                messages.append(HumanMessage(RESEARCH_MUST_SEARCH))
                continue
            # Calls beyond the budget are dropped. That only happens when the budget is used up,
            # and then the loop ends, so the model never sees a tool_use without its result.
            allowed = response.tool_calls[: max_tool_calls - calls_made]
            results = await execute(allowed)
            messages.extend([response, *results])

        question = last_user_text(state["messages"]).strip()
        if (
            not searched
            and calls_made < max_tool_calls
            and SEARCH_TOOL in tools_by_name
            and question
        ):
            # Last resort, so evidence is not empty for lack of trying.
            logger.info("Research model never searched; fallback search with the user message")
            await execute(
                [
                    ToolCall(
                        name=SEARCH_TOOL,
                        args={"query": question},
                        id="fallback_search",
                        type="tool_call",
                    )
                ]
            )

        iterations = state.get("iterations", 0) + 1
        evidence = merge_evidence(state.get("evidence") or [], found)
        logger.info(
            "Research round %d: %d tool calls, %d new hits, %d evidence items",
            iterations,
            calls_made,
            len(found),
            len(evidence),
        )
        return {"evidence": evidence, "iterations": iterations}

    return research
