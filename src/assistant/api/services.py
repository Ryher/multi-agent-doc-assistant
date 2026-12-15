"""Long-lived objects of the API (graph, MCP tools, HTTP client) and how they are built."""

from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Awaitable, Callable, Sequence
from contextlib import AsyncExitStack
from dataclasses import dataclass, field
from urllib.parse import urljoin

import httpx
from fastapi import Request
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from assistant.config import Settings
from assistant.graph import build_graph, checkpoint_serde
from assistant.llm import get_chat_model, get_fast_chat_model

logger = logging.getLogger(__name__)

MCP_WAIT_SECONDS = 60.0
MCP_MAX_DELAY_SECONDS = 10.0


@dataclass
class Services:
    """Everything the routes need; built once in the app lifespan (`app.state.services`)."""

    settings: Settings
    graph: CompiledStateGraph
    tools: dict[str, BaseTool]
    http: httpx.AsyncClient  # for the MCP server's /health
    active_threads: set[str] = field(default_factory=set)  # threads with a running turn

    @property
    def mcp_health_url(self) -> str:
        """`/health` on the MCP server's host (the MCP endpoint itself lives under `/mcp`)."""
        return urljoin(self.settings.mcp_docs_url, "/health")


def get_services(request: Request) -> Services:
    """FastAPI dependency: the services built at startup."""
    return request.app.state.services


async def load_tools_with_retry(
    load: Callable[[], Awaitable[Sequence[BaseTool]]],
    url: str,
    *,
    wait_seconds: float = MCP_WAIT_SECONDS,
    sleep: Callable[[float], Awaitable[object]] = asyncio.sleep,
) -> list[BaseTool]:
    """Call `load` (list the MCP tools) until it works, with backoff, for up to `wait_seconds` s.

    In Docker the API may start before the MCP server is ready; failing after a clear log line
    lets the container restart policy take over.
    """
    deadline = time.monotonic() + wait_seconds
    delay = 1.0
    attempt = 0
    while True:
        attempt += 1
        try:
            tools = list(await load())
        except Exception as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError(
                    f"MCP server at {url} not reachable after {wait_seconds:.0f} s "
                    f"({attempt} attempts): {exc!r}"
                ) from exc
            wait = min(delay, remaining)
            logger.warning(
                "MCP server at %s not reachable (attempt %d: %r); retrying in %.0f s",
                url,
                attempt,
                exc,
                wait,
            )
            await sleep(wait)
            delay = min(delay * 2, MCP_MAX_DELAY_SECONDS)
            continue
        logger.info("MCP tools from %s: %s", url, ", ".join(tool.name for tool in tools))
        return tools


async def build_graph_from_settings(
    settings: Settings, stack: AsyncExitStack
) -> tuple[CompiledStateGraph, list[BaseTool]]:
    """Real wiring: Claude models, MCP tools over Streamable HTTP, SQLite checkpointer.

    Resources that need closing (the SQLite connection) are registered on `stack`.
    """
    import aiosqlite
    from langchain_mcp_adapters.client import MultiServerMCPClient
    from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

    # Models first: a missing ANTHROPIC_API_KEY should fail at once, not after waiting for MCP.
    model = get_chat_model(settings)
    fast_model = get_fast_chat_model(settings)

    client = MultiServerMCPClient(
        {"docs": {"transport": "streamable_http", "url": settings.mcp_docs_url}}
    )
    tools = await load_tools_with_retry(client.get_tools, settings.mcp_docs_url)

    settings.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
    conn = await stack.enter_async_context(aiosqlite.connect(settings.sqlite_path))
    checkpointer = AsyncSqliteSaver(conn, serde=checkpoint_serde())
    await checkpointer.setup()
    logger.info("Conversation state in %s", settings.sqlite_path)

    return build_graph(model, fast_model, tools, checkpointer), tools
