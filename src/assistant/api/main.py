"""FastAPI app: chat UI, `/api/*` (SSE chat, threads, documents) and `/health` (SPEC section 7).

Run with ``uv run uvicorn assistant.api.main:app``. The lifespan builds the expensive objects once:
Claude models, MCP tools (waiting up to ~60 s for the MCP server), the SQLite checkpointer and the
graph. Tests call `create_app(...)` with a fake graph and fake tools instead.
"""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator, Sequence
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.tools import BaseTool
from langgraph.graph.state import CompiledStateGraph

from assistant.api.routes import api, router
from assistant.api.services import Services, build_graph_from_settings
from assistant.config import Settings, get_settings
from assistant.logging import setup_logging

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).resolve().parent / "static"
INDEX_HTML = STATIC_DIR / "index.html"


def create_app(
    settings: Settings | None = None,
    *,
    graph: CompiledStateGraph | None = None,
    tools: Sequence[BaseTool] | None = None,
    health_transport: httpx.AsyncBaseTransport | None = None,
) -> FastAPI:
    """Build the app.

    Args:
        settings: Defaults to `get_settings()`, read at startup (not at import).
        graph: Injected compiled graph (tests). If omitted, the lifespan builds the real one
            (Claude, MCP tools over HTTP, `AsyncSqliteSaver`) and configures logging.
        tools: Document tools for `/api/documents` when `graph` is injected.
        health_transport: httpx transport for the MCP `/health` check (tests: `MockTransport`).
    """

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        resolved = settings or get_settings()
        async with AsyncExitStack() as stack:
            if graph is None:
                setup_logging(resolved.log_level)
                logger.info("Starting API (MCP server: %s)", resolved.mcp_docs_url)
                built_graph, built_tools = await build_graph_from_settings(resolved, stack)
            else:
                built_graph, built_tools = graph, list(tools or [])
            if resolved.api_key is None:
                logger.error("API_KEY is not set: all /api/* requests are rejected with 503")
            http = await stack.enter_async_context(httpx.AsyncClient(transport=health_transport))
            app.state.services = Services(
                settings=resolved,
                graph=built_graph,
                tools={tool.name: tool for tool in built_tools},
                http=http,
            )
            logger.info("API ready")
            yield

    app = FastAPI(
        title="Dokumentenassistent",
        description="Multi-Agent-Dokumentenassistent: Fragen zu Firmenberichten mit Quellen.",
        lifespan=lifespan,
    )
    app.include_router(api)
    app.include_router(router)

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        # no-cache: the browser revalidates, so a new UI version shows up without a hard reload.
        return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})

    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")
    return app


app = create_app()
