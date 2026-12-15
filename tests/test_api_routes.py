"""Non-streaming routes: auth, thread history, documents, health, UI (SPEC section 7.1)."""

import httpx
import pytest
from api_fakes import AUTH, client_for, make_app, make_graph
from graph_fakes import fake_list_documents, tool_calls
from langchain_core.tools import StructuredTool

from assistant.api.routes import documents_from_tool_result
from assistant.graph import Grade, RouteDecision

RESEARCH = RouteDecision(reason="needs documents", route="research")
DIRECT = RouteDecision(reason="small talk", route="direct")
OK = Grade(grounded=True, unsupported_claims=[], suggested_query=None)


# --- auth ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/api/threads/abc", "/api/documents"])
async def test_api_routes_require_key(path):
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools)) as client:
        assert (await client.get(path)).status_code == 401
        assert (await client.get(path, headers={"X-API-Key": "nope"})).status_code == 401


async def test_api_closed_when_server_has_no_key():
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools, api_key=None)) as client:
        response = await client.get("/api/documents", headers={"X-API-Key": ""})
        chat = await client.post("/api/chat", json={"message": "Hallo"}, headers=AUTH)
    assert response.status_code == 503
    assert "API_KEY" in response.json()["detail"]
    assert chat.status_code == 503


# --- threads ------------------------------------------------------------------------------------


async def test_thread_history_shape():
    graph, tools, *_ = make_graph(
        {"RouteDecision": [RESEARCH, DIRECT], "Grade": [OK]},
        [tool_calls("ACME revenue"), "ok", "Revenue was $5bn [1].", "Gern geschehen."],
    )
    app = make_app(graph, tools)
    async with client_for(app) as client:
        for text in ("Umsatz?", "Danke!"):
            await client.post(
                "/api/chat", json={"thread_id": "t-hist", "message": text}, headers=AUTH
            )
        response = await client.get("/api/threads/t-hist", headers=AUTH)

    assert response.status_code == 200
    assert response.json() == {
        "thread_id": "t-hist",
        "messages": [
            {"role": "user", "content": "Umsatz?"},
            {
                "role": "assistant",
                "content": "Revenue was $5bn [1].",
                "sources": [
                    {"n": 1, "source": "ACME_2022_10K.pdf", "page": 3, "text": "Revenue was $5bn."}
                ],
                "grounded": True,
            },
            {"role": "user", "content": "Danke!"},
            {"role": "assistant", "content": "Gern geschehen.", "sources": [], "grounded": True},
        ],
    }


async def test_unknown_thread_is_404():
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools)) as client:
        response = await client.get("/api/threads/nope", headers=AUTH)
    assert response.status_code == 404


# --- documents ----------------------------------------------------------------------------------


async def test_documents_via_list_tool():
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools)) as client:
        response = await client.get("/api/documents", headers=AUTH)
    assert response.status_code == 200
    assert response.json() == [
        {"source": "ACME_2022_10K.pdf", "pages": 120, "chunks": 800, "indexed_at": "x"}
    ]


async def test_documents_tool_failure_is_502():
    async def list_documents() -> list:
        """List the indexed documents."""
        raise ConnectionError("MCP down")

    failing = StructuredTool.from_function(coroutine=list_documents)
    graph, _, *_ = make_graph({}, [])
    async with client_for(make_app(graph, [failing])) as client:
        response = await client.get("/api/documents", headers=AUTH)
    assert response.status_code == 502


async def test_documents_without_tool_is_503():
    graph, _, *_ = make_graph({}, [])
    async with client_for(make_app(graph, [])) as client:
        response = await client.get("/api/documents", headers=AUTH)
    assert response.status_code == 503


def test_documents_from_mcp_shapes():
    from langchain_core.messages import ToolMessage

    doc = {"source": "a.pdf", "pages": 1, "chunks": 2, "indexed_at": "t"}
    structured = ToolMessage(
        "ignored", tool_call_id="1", artifact={"structured_content": {"result": [doc]}}
    )
    text_block = ToolMessage([{"type": "text", "text": '[{"source": "a.pdf"}]'}], tool_call_id="1")
    hint = ToolMessage("No documents are indexed yet.", tool_call_id="1")
    assert documents_from_tool_result(structured) == [doc]
    assert documents_from_tool_result(text_block) == [{"source": "a.pdf"}]
    assert documents_from_tool_result(hint) == []
    assert documents_from_tool_result([doc]) == [doc]


# --- health -------------------------------------------------------------------------------------


async def test_health_ok_without_auth():
    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(str(request.url))
        return httpx.Response(200, json={"status": "ok", "qdrant": "ok", "collection": "docs"})

    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools, health_handler=handler)) as client:
        response = await client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "api": "ok",
        "mcp": "ok",
        "qdrant": "ok",
        "collection": "docs",
    }
    assert seen == ["http://mcp-docs:8001/health"]


async def test_health_degraded_when_qdrant_down():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(503, json={"status": "error", "qdrant": "unreachable"})

    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools, health_handler=handler)) as client:
        response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["status"] == "degraded"
    assert response.json()["mcp"] == "ok"
    assert response.json()["qdrant"] == "unreachable"


async def test_health_degraded_when_mcp_unreachable():
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools, health_handler=handler)) as client:
        response = await client.get("/health")
    assert response.status_code == 503
    assert response.json()["mcp"] == "unreachable"


# --- UI -----------------------------------------------------------------------------------------


async def test_index_serves_chat_ui():
    graph, *_ = make_graph({}, [])
    async with client_for(make_app(graph, [fake_list_documents()])) as client:
        response = await client.get("/")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    assert "api/chat" in response.text
