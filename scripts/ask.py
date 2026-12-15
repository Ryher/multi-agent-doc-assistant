"""Ask the agent graph one question against the real services (Claude + MCP server).

Usage::

    uv run python scripts/ask.py "What was 3M's FY2022 capital expenditure?"
    uv run python scripts/ask.py "Und der Umsatz?" --thread demo --db data/state/ask.sqlite

Needs ``ANTHROPIC_API_KEY`` and a running MCP server at ``MCP_DOCS_URL``
(e.g. ``uv run python -m assistant.mcp_server`` with ``MCP_DOCS_URL=http://localhost:8001/mcp``).
Costs API credits. Prints a status line per graph node, the answer, its sources and whether the
grader considered it grounded. Without ``--db`` the conversation is kept only for this run.
"""

from __future__ import annotations

import argparse
import asyncio
import sys
import uuid
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any

from langchain_core.messages import HumanMessage

from assistant.config import get_settings
from assistant.graph import build_graph, checkpoint_serde, numbered_sources
from assistant.llm import get_chat_model, get_fast_chat_model
from assistant.logging import setup_logging

STATUS = {
    "router": "Analysiere Frage …",
    "research": "Durchsuche Dokumente …",
    "answer": "Formuliere Antwort …",
    "grader": "Prüfe Antwort …",
}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Ask the document assistant a question (real Claude + MCP server)."
    )
    parser.add_argument("question", help="The question, in English or German.")
    parser.add_argument(
        "--thread", default=None, help="Conversation thread id (default: a new random id)."
    )
    parser.add_argument(
        "--db",
        type=Path,
        default=None,
        help="SQLite file for the conversation history (keeps --thread across runs).",
    )
    parser.add_argument("--verbose", action="store_true", help="Log node details (INFO).")
    return parser.parse_args(argv)


def describe_update(node: str, update: dict[str, Any] | None) -> str:
    update = update or {}
    line = f"[{node}] {STATUS.get(node, '')}"
    if node == "router" and update.get("route"):
        line += f" route={update['route']}"
    elif node == "research":
        line += f" round={update.get('iterations')} evidence={len(update.get('evidence', []))}"
    elif node == "grader" and update.get("grade") is not None:
        grade = update["grade"]
        line += f" grounded={grade.grounded}"
        if not grade.grounded:
            line += f" unsupported={grade.unsupported_claims} next_query={grade.suggested_query!r}"
    return line


async def main(args: argparse.Namespace) -> int:
    import aiosqlite
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    settings = get_settings()
    setup_logging("INFO" if args.verbose else "WARNING")

    client = MultiServerMCPClient(
        {"docs": {"transport": "streamable_http", "url": settings.mcp_docs_url}}
    )
    tools = await client.get_tools()
    print(f"MCP tools: {', '.join(tool.name for tool in tools)}")

    async with AsyncExitStack() as stack:
        if args.db is not None:
            args.db.parent.mkdir(parents=True, exist_ok=True)
            conn = await stack.enter_async_context(aiosqlite.connect(args.db))
            checkpointer = AsyncSqliteSaver(conn, serde=checkpoint_serde())
        else:
            checkpointer = InMemorySaver(serde=checkpoint_serde())
        graph = build_graph(
            get_chat_model(settings), get_fast_chat_model(settings), tools, checkpointer
        )

        thread_id = args.thread or str(uuid.uuid4())
        config = {"configurable": {"thread_id": thread_id}}
        async for chunk in graph.astream(
            {"messages": [HumanMessage(args.question)]}, config, stream_mode="updates"
        ):
            for node, update in chunk.items():
                print(describe_update(node, update))

        state = (await graph.aget_state(config)).values

    print("\n" + state["messages"][-1].text + "\n")
    sources = numbered_sources(state.get("evidence") or [])
    if sources:
        print("Quellen:")
        for source in sources:
            excerpt = " ".join(source["text"].split())[:160]
            print(f"  [{source['n']}] {source['source']}, S. {source['page']}: {excerpt} …")
    print(f"\ngrounded={state.get('grounded')}  thread={thread_id}")
    return 0


if __name__ == "__main__":
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(asyncio.run(main(parse_args())))
