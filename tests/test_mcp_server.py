"""MCP server tools through an in-process MCP client session (no network, no real model).

FakeEmbedder vectors are hashes, so a query only matches a chunk with exactly the same text:
the test pages are short (one chunk per page) and searched with their exact text.
"""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

import pytest
from langchain_core.messages import ToolMessage
from langchain_mcp_adapters.tools import load_mcp_tools
from mcp import ClientSession
from mcp.server.fastmcp import FastMCP
from mcp.shared.memory import create_connected_server_and_client_session
from qdrant_client import QdrantClient
from starlette.testclient import TestClient

from assistant.embeddings import FakeEmbedder
from assistant.graph.nodes.research import evidence_from_tool_result
from assistant.graph.state import Evidence
from assistant.mcp_server import MAX_TOP_K, create_server
from assistant.rag.chunking import Chunker
from assistant.rag.pdf import extract_pages
from assistant.rag.store import DocumentStore, chunk_id

DIMS = 32
COLLECTION = "test_docs"
PAGES_A = [
    "Revenue for fiscal 2022 was 23.6 billion dollars.",
    "",
    "Gross margin improved to 45 percent.",
]
PAGES_B = ["Capital expenditures were 1.5 billion dollars.", "Dividends were raised again."]


@pytest.fixture
def store() -> DocumentStore:
    s = DocumentStore(QdrantClient(":memory:"), COLLECTION, FakeEmbedder(DIMS))
    s.ensure_collection()
    return s


@pytest.fixture
def indexed_store(store: DocumentStore, make_pdf) -> DocumentStore:
    chunker = Chunker(chunk_size=1000, chunk_overlap=150)
    for pages, source in [(PAGES_A, "ACME_2022_10K.pdf"), (PAGES_B, "BETA_2023_10K.pdf")]:
        chunks = chunker.split(source, extract_pages(make_pdf(pages, name=source)))
        store.upsert_document(source, f"hash-{source}", chunks)
    return store


@pytest.fixture
def server(indexed_store: DocumentStore, make_settings) -> FastMCP:
    return create_server(indexed_store, make_settings())


@asynccontextmanager
async def connect(server: FastMCP) -> AsyncIterator[ClientSession]:
    async with create_connected_server_and_client_session(server) as session:
        yield session


# --- tool listing -------------------------------------------------------------------------------


async def test_lists_both_tools_with_schemas(server: FastMCP) -> None:
    async with connect(server) as session:
        tools = {tool.name: tool for tool in (await session.list_tools()).tools}

    assert set(tools) == {"search_documents", "list_documents"}

    search = tools["search_documents"]
    props = search.inputSchema["properties"]
    assert search.inputSchema["required"] == ["query"]
    assert set(props) == {"query", "top_k", "source"}
    assert props["top_k"]["default"] == 5
    assert props["top_k"]["minimum"] == 1
    assert props["top_k"]["maximum"] == MAX_TOP_K == 20
    assert props["query"]["minLength"] == 1
    for phrase in ("10-K", "English", "page", "list_documents"):
        assert phrase in search.description
    hit_schema = search.outputSchema["properties"]["result"]
    assert hit_schema["type"] == "array"

    listing = tools["list_documents"]
    assert listing.inputSchema.get("properties", {}) == {}
    assert listing.outputSchema["properties"]["result"]["type"] == "array"
    assert search.annotations.readOnlyHint and listing.annotations.readOnlyHint


# --- search_documents ---------------------------------------------------------------------------


async def test_search_returns_hits_with_page(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool(
            "search_documents", {"query": "Gross margin improved to 45 percent.", "top_k": 3}
        )

    assert not result.isError
    hits = result.structuredContent["result"]
    assert len(hits) == 3
    best = hits[0]
    assert set(best) == {"chunk_id", "source", "page", "text", "score"}
    assert best["source"] == "ACME_2022_10K.pdf"
    assert best["page"] == 3  # 1-based; page 2 has no text
    assert best["text"] == "Gross margin improved to 45 percent."
    assert best["chunk_id"] == chunk_id("ACME_2022_10K.pdf", 1)
    assert best["score"] == pytest.approx(1.0)
    assert [h["score"] for h in hits] == sorted((h["score"] for h in hits), reverse=True)
    # The text block an LLM reads carries the same hits as JSON.
    assert len(result.content) == 1
    assert '"page": 3' in result.content[0].text


async def test_search_source_filter(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool(
            "search_documents",
            {"query": "Gross margin improved to 45 percent.", "source": "BETA_2023_10K.pdf"},
        )
    hits = result.structuredContent["result"]
    assert len(hits) == 2
    assert {h["source"] for h in hits} == {"BETA_2023_10K.pdf"}


async def test_search_unknown_source_returns_empty_list(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool(
            "search_documents", {"query": "revenue", "source": "NOPE.pdf"}
        )
    assert not result.isError
    assert result.structuredContent == {"result": []}
    assert "list_documents" in result.content[0].text


async def test_search_empty_index_returns_empty_list(store: DocumentStore, make_settings) -> None:
    async with connect(create_server(store, make_settings())) as session:
        result = await session.call_tool("search_documents", {"query": "revenue"})
    assert not result.isError
    assert result.structuredContent == {"result": []}
    assert result.content[0].text.startswith("No passages found")


@pytest.mark.parametrize("top_k", [0, -1, MAX_TOP_K + 1])
async def test_search_rejects_top_k_out_of_range(server: FastMCP, top_k: int) -> None:
    async with connect(server) as session:
        result = await session.call_tool("search_documents", {"query": "revenue", "top_k": top_k})
    assert result.isError
    assert f"top_k must be between 1 and {MAX_TOP_K}, got {top_k}" in result.content[0].text


async def test_search_accepts_top_k_bounds(server: FastMCP) -> None:
    async with connect(server) as session:
        low = await session.call_tool("search_documents", {"query": "revenue", "top_k": 1})
        high = await session.call_tool("search_documents", {"query": "revenue", "top_k": 20})
    assert len(low.structuredContent["result"]) == 1
    assert len(high.structuredContent["result"]) == 4  # all chunks of both documents


@pytest.mark.parametrize("query", ["", "   "])
async def test_search_rejects_empty_query(server: FastMCP, query: str) -> None:
    async with connect(server) as session:
        result = await session.call_tool("search_documents", {"query": query})
    assert result.isError
    assert "query must not be empty" in result.content[0].text


async def test_search_requires_query(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool("search_documents", {"top_k": 3})
    assert result.isError
    assert "query" in result.content[0].text


# --- list_documents -----------------------------------------------------------------------------


async def test_list_documents(server: FastMCP) -> None:
    async with connect(server) as session:
        result = await session.call_tool("list_documents", {})
    assert not result.isError
    docs = result.structuredContent["result"]
    assert [d["source"] for d in docs] == ["ACME_2022_10K.pdf", "BETA_2023_10K.pdf"]
    acme = docs[0]
    assert set(acme) == {"source", "pages", "chunks", "indexed_at"}  # no file_hash
    assert acme["pages"] == 3
    assert acme["chunks"] == 2
    assert acme["indexed_at"]


async def test_list_documents_empty(store: DocumentStore, make_settings) -> None:
    async with connect(create_server(store, make_settings())) as session:
        result = await session.call_tool("list_documents", {})
    assert result.structuredContent == {"result": []}
    assert result.content[0].text == "No documents are indexed yet."


# --- langchain-mcp-adapters -> research node (Phase 3 <-> Phase 4) -------------------------------


async def test_langchain_tools_feed_research_evidence(server: FastMCP) -> None:
    async with connect(server) as session:
        tools = {tool.name: tool for tool in await load_mcp_tools(session)}
        assert set(tools) == {"search_documents", "list_documents"}

        # Invoked with a full tool call, exactly like the research node does.
        message = await tools["search_documents"].ainvoke(
            {
                "name": "search_documents",
                "args": {"query": "Capital expenditures were 1.5 billion dollars.", "top_k": 2},
                "id": "call_1",
                "type": "tool_call",
            }
        )
        listing = await tools["list_documents"].ainvoke(
            {"name": "list_documents", "args": {}, "id": "call_2", "type": "tool_call"}
        )
        failed = await tools["search_documents"].ainvoke(
            {
                "name": "search_documents",
                "args": {"query": "x", "top_k": 99},
                "id": "call_3",
                "type": "tool_call",
            }
        )

    assert isinstance(message, ToolMessage)
    assert message.artifact["structured_content"]["result"][0]["page"] == 1
    evidence = evidence_from_tool_result(message)
    assert len(evidence) == 2  # structured content only, not counted twice via the text block
    assert all(isinstance(e, Evidence) for e in evidence)
    best = evidence[0]
    assert best.model_dump(exclude={"score"}) == {
        "chunk_id": chunk_id("BETA_2023_10K.pdf", 0),
        "source": "BETA_2023_10K.pdf",
        "page": 1,
        "text": "Capital expenditures were 1.5 billion dollars.",
    }
    assert best.score == pytest.approx(1.0)
    # The text content alone (what Claude sees) parses to the same evidence.
    assert evidence_from_tool_result(message.content) == evidence

    assert evidence_from_tool_result(listing) == []  # document list is not evidence
    assert listing.artifact["structured_content"]["result"][1]["source"] == "BETA_2023_10K.pdf"

    assert failed.status == "error"
    assert "top_k must be between" in str(failed.content)
    assert evidence_from_tool_result(failed) == []


# --- /health ------------------------------------------------------------------------------------


def test_health_ok(server: FastMCP) -> None:
    response = TestClient(server.streamable_http_app()).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok", "qdrant": "ok", "collection": COLLECTION}


def test_health_missing_collection(make_settings) -> None:
    store = DocumentStore(QdrantClient(":memory:"), COLLECTION, FakeEmbedder(DIMS))
    response = TestClient(create_server(store, make_settings()).streamable_http_app()).get(
        "/health"
    )
    assert response.status_code == 503
    assert response.json()["qdrant"] == "collection missing"


def test_health_qdrant_unreachable(store: DocumentStore, make_settings) -> None:
    class BrokenClient:
        def collection_exists(self, name: str) -> bool:
            raise ConnectionError("connection refused")

    store.client = BrokenClient()  # type: ignore[assignment]
    response = TestClient(create_server(store, make_settings()).streamable_http_app()).get(
        "/health"
    )
    assert response.status_code == 503
    body = response.json()
    assert body["status"] == "error"
    assert body["qdrant"] == "unreachable"
    assert "connection refused" in body["error"]
