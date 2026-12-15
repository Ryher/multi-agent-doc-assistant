"""MCP server `mcp-docs`: document search over the Qdrant index as MCP tools (SPEC section 6).

`create_server` builds a FastMCP instance around an injected `DocumentStore`, so tests can use an
in-memory Qdrant and a fake embedder. The server never calls an LLM; it only embeds queries.

Both tools return a `CallToolResult` with
- `structuredContent = {"result": [...]}` (validated against the advertised output schema), which
  `langchain-mcp-adapters` hands over as the `ToolMessage` artifact `{"structured_content": ...}`,
- one text block with the same list as JSON (what an LLM reads), or a short hint if it is empty.
"""

from __future__ import annotations

import json
import logging
from typing import Annotated, Any, Literal

import anyio
from mcp.server.fastmcp import FastMCP
from mcp.server.fastmcp.exceptions import ToolError
from mcp.types import CallToolResult, TextContent, ToolAnnotations
from pydantic import BaseModel, Field
from starlette.requests import Request
from starlette.responses import JSONResponse

from assistant.config import Settings
from assistant.rag.store import DocumentStore, SearchHit

logger = logging.getLogger(__name__)

SERVER_NAME = "mcp-docs"
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8001
MCP_PATH = "/mcp"
MIN_TOP_K = 1
MAX_TOP_K = 20
DEFAULT_TOP_K = 5

_LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}

SERVER_INSTRUCTIONS = """\
Search tools over a collection of company financial reports (PDF): mostly annual reports \
(Form 10-K) of US public companies, plus some quarterly reports (10-Q) and earnings releases. \
All documents are in English. Use list_documents to see which reports are indexed, and \
search_documents to find passages; every passage comes with its file name and page number \
for citations."""

SEARCH_DESCRIPTION = f"""\
Semantic search over the indexed company financial reports (PDF files): mostly annual reports \
(Form 10-K) of US public companies, plus some quarterly reports (10-Q) and earnings releases. \
The documents are in English, so write the query in English, even if the user asked in \
another language.

Write specific queries that name the company, the metric and the period, e.g. \
"3M capital expenditures fiscal year 2022" or "Ulta Beauty net sales fourth quarter 2023". \
Search several times with different wording for multi-part questions. Matching is by meaning, \
not by exact keywords; numbers inside financial tables are often extracted as plain text.

Parameters:
- query: the search text (English, specific, not empty).
- top_k: number of passages to return, {MIN_TOP_K} to {MAX_TOP_K} (default {DEFAULT_TOP_K}).
- source: optional exact file name of one document (as returned by list_documents, e.g. \
"3M_2022_10K.pdf") to search only that document. An unknown file name returns no passages; \
omit it to search all documents.

Returns a list of passages, best match first, each with: chunk_id (stable passage id), source \
(file name), page (1-based page number in the PDF - use it with source when citing), text \
(the passage) and score (cosine similarity, higher is more relevant; only comparable within \
one search). An empty list means nothing was found."""

LIST_DESCRIPTION = """\
List all indexed documents (company financial reports: 10-K annual reports, 10-Q quarterly \
reports, earnings releases). Each entry has: source (file name, usable as the source filter \
of search_documents; the name usually encodes company, year and report type, e.g. \
"3M_2022_10K.pdf"), pages (number of pages), chunks (number of indexed passages) and \
indexed_at (UTC time of indexing, ISO 8601). Takes no parameters."""

_READ_ONLY = ToolAnnotations(readOnlyHint=True, idempotentHint=True, openWorldHint=False)


class DocumentSummary(BaseModel):
    """One entry of `list_documents` (the store's `DocumentInfo` without the file hash)."""

    source: str
    pages: int
    chunks: int
    indexed_at: str


def _result(items: list[BaseModel], empty_text: str) -> CallToolResult:
    data = [item.model_dump(mode="json") for item in items]
    text = json.dumps(data, ensure_ascii=False, indent=2) if data else empty_text
    return CallToolResult(
        content=[TextContent(type="text", text=text)],
        structuredContent={"result": data},
    )


def _fastmcp_log_level(level: str) -> _LogLevel:
    level = level.upper()
    return level if level in _LOG_LEVELS else "INFO"  # type: ignore[return-value]


def create_server(
    store: DocumentStore,
    settings: Settings,
    *,
    host: str = DEFAULT_HOST,
    port: int = DEFAULT_PORT,
) -> FastMCP:
    """Build the MCP server around `store`. Serve with `server.run("streamable-http")`.

    Streamable HTTP is served at `MCP_PATH`, statelessly (the tools need no session state, and
    `langchain-mcp-adapters` opens a fresh session per tool call). `GET /health` reports whether
    Qdrant and the collection are reachable (for container health checks).
    """
    mcp = FastMCP(
        SERVER_NAME,
        instructions=SERVER_INSTRUCTIONS,
        host=host,
        port=port,
        streamable_http_path=MCP_PATH,
        stateless_http=True,
        log_level=_fastmcp_log_level(settings.log_level),
    )

    @mcp.tool(
        name="search_documents",
        title="Search financial reports",
        description=SEARCH_DESCRIPTION,
        annotations=_READ_ONLY,
    )
    async def search_documents(
        # Bounds are advertised in the schema but checked below, for clearer error messages
        # than pydantic's validation output.
        query: Annotated[
            str,
            Field(
                description="English search text naming company, metric and period.",
                json_schema_extra={"minLength": 1},
            ),
        ],
        top_k: Annotated[
            int,
            Field(
                description=f"Number of passages to return ({MIN_TOP_K}-{MAX_TOP_K}).",
                json_schema_extra={"minimum": MIN_TOP_K, "maximum": MAX_TOP_K},
            ),
        ] = DEFAULT_TOP_K,
        source: Annotated[
            str | None,
            Field(description="Exact file name of one document to search in; omit for all."),
        ] = None,
    ) -> Annotated[CallToolResult, list[SearchHit]]:
        query = query.strip()
        if not query:
            raise ToolError("query must not be empty; pass a specific English search text.")
        if not MIN_TOP_K <= top_k <= MAX_TOP_K:
            raise ToolError(f"top_k must be between {MIN_TOP_K} and {MAX_TOP_K}, got {top_k}.")
        source = (source or "").strip() or None

        # Embedding (CPU) and the Qdrant call are blocking: keep them off the event loop.
        hits = await anyio.to_thread.run_sync(lambda: store.search(query, top_k, source))
        logger.info(
            "search_documents(%r, top_k=%d, source=%r): %d hits", query, top_k, source, len(hits)
        )
        if source is not None and not hits:
            empty = (
                f"No passages found in {source!r}. Check the file name with list_documents, "
                "or search without source."
            )
        else:
            empty = "No passages found. Try different wording or a more specific query."
        return _result(hits, empty)

    @mcp.tool(
        name="list_documents",
        title="List indexed reports",
        description=LIST_DESCRIPTION,
        annotations=_READ_ONLY,
    )
    async def list_documents() -> Annotated[CallToolResult, list[DocumentSummary]]:
        documents = await anyio.to_thread.run_sync(store.list_documents)
        summaries = [
            DocumentSummary.model_validate(doc.model_dump(exclude={"file_hash"}))
            for doc in documents
        ]
        return _result(summaries, "No documents are indexed yet.")

    @mcp.custom_route("/health", methods=["GET"], include_in_schema=False)
    async def health(request: Request) -> JSONResponse:
        body: dict[str, Any] = {"status": "ok", "qdrant": "ok", "collection": store.collection}
        try:
            exists = await anyio.to_thread.run_sync(
                lambda: store.client.collection_exists(store.collection)
            )
        except Exception as exc:  # any failure here means "not reachable"
            logger.warning("Health check: Qdrant not reachable: %s", exc)
            body.update(status="error", qdrant="unreachable", error=str(exc))
            return JSONResponse(body, status_code=503)
        if not exists:
            body.update(status="error", qdrant="collection missing")
            return JSONResponse(body, status_code=503)
        return JSONResponse(body)

    return mcp
