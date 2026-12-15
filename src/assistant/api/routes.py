"""HTTP routes (SPEC section 7.1): chat (SSE), thread history, documents, health."""

from __future__ import annotations

import contextlib
import json
import logging
import uuid
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

import httpx
from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import BaseModel, Field, StringConstraints, field_validator

from assistant.api.auth import require_api_key
from assistant.api.services import Services, get_services
from assistant.api.sse import (
    BUSY_MESSAGE,
    SSE_HEADERS,
    format_sse,
    graph_events,
    stream_until_disconnect,
)

logger = logging.getLogger(__name__)

MAX_MESSAGE_CHARS = 8_000
THREAD_ID_PATTERN = r"^[A-Za-z0-9_.:-]{1,128}$"
LIST_DOCUMENTS = "list_documents"
HEALTH_TIMEOUT_SECONDS = 5.0

ThreadId = Annotated[str, StringConstraints(pattern=THREAD_ID_PATTERN)]

ServicesDep = Annotated[Services, Depends(get_services)]

router = APIRouter()
api = APIRouter(prefix="/api", dependencies=[Depends(require_api_key)])


# --- models -------------------------------------------------------------------------------------


class ChatRequest(BaseModel):
    thread_id: ThreadId | None = Field(
        default=None,
        description="Conversation id (letters, digits, `_.:-`, max. 128). New thread if omitted.",
    )
    message: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=MAX_MESSAGE_CHARS),
    ]

    @field_validator("thread_id", mode="before")
    @classmethod
    def _blank_thread_is_new(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value.strip() if isinstance(value, str) else value


class Source(BaseModel):
    n: int
    source: str
    page: int
    text: str


class ThreadMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    sources: list[Source] | None = None
    grounded: bool | None = None


class ThreadHistory(BaseModel):
    thread_id: str
    messages: list[ThreadMessage]


class DocumentInfo(BaseModel):
    source: str
    pages: int | None = None
    chunks: int | None = None
    indexed_at: str | None = None


# --- chat ---------------------------------------------------------------------------------------


@api.post(
    "/chat",
    response_class=StreamingResponse,
    responses={200: {"content": {"text/event-stream": {}}, "description": "SSE stream"}},
)
async def chat(body: ChatRequest, request: Request, services: ServicesDep) -> StreamingResponse:
    """Run one turn and stream it as Server-Sent Events (SPEC section 7.2)."""
    thread_id = body.thread_id or str(uuid.uuid4())

    async def events() -> AsyncIterator[str]:
        # The busy check lives inside the stream so the flag is always released by `finally`.
        if thread_id in services.active_threads:
            yield format_sse("error", {"message": BUSY_MESSAGE})
            return
        services.active_threads.add(thread_id)
        try:
            source = graph_events(services.graph, body.message, thread_id)
            async with contextlib.aclosing(
                stream_until_disconnect(source, request.is_disconnected)
            ) as stream:
                async for chunk in stream:
                    yield chunk
        finally:
            services.active_threads.discard(thread_id)

    logger.info("Chat turn in thread %s (%d chars)", thread_id, len(body.message))
    return StreamingResponse(events(), media_type="text/event-stream", headers=SSE_HEADERS)


# --- threads ------------------------------------------------------------------------------------


def _to_thread_message(message: Any) -> ThreadMessage | None:
    """Human messages and final answers; anything else (none expected) is skipped."""
    if isinstance(message, HumanMessage):
        return ThreadMessage(role="user", content=message.text)
    if isinstance(message, AIMessage) and not message.tool_calls:
        extra = message.additional_kwargs or {}
        sources = extra.get("sources")
        grounded = extra.get("grounded")
        return ThreadMessage(
            role="assistant",
            content=message.text,
            sources=sources if isinstance(sources, list) else None,
            grounded=grounded if isinstance(grounded, bool) else None,
        )
    return None


@api.get("/threads/{thread_id}", response_model=ThreadHistory, response_model_exclude_none=True)
async def get_thread(thread_id: ThreadId, services: ServicesDep) -> ThreadHistory:
    """Message history of a conversation: questions and final answers with sources."""
    snapshot = await services.graph.aget_state({"configurable": {"thread_id": thread_id}})
    raw = (snapshot.values or {}).get("messages") or []
    if not raw:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Gespräch nicht gefunden.")
    messages = [m for m in map(_to_thread_message, raw) if m is not None]
    return ThreadHistory(thread_id=thread_id, messages=messages)


# --- documents ----------------------------------------------------------------------------------


def documents_from_tool_result(result: Any) -> list[dict[str, Any]]:
    """Entries of a `list_documents` result in any of the shapes the MCP adapter produces.

    Preferred: the artifact's `structured_content = {"result": [...]}` (SPEC section 6); fallback:
    the JSON text block (an empty index returns a hint text instead, which yields `[]`).
    """
    if isinstance(result, ToolMessage):
        artifact = result.artifact
        if isinstance(artifact, dict):
            structured = artifact.get("structured_content") or artifact.get("structuredContent")
            if isinstance(structured, dict) and isinstance(structured.get("result"), list):
                return [item for item in structured["result"] if isinstance(item, dict)]
        result = result.content
    if isinstance(result, list):
        if all(isinstance(item, dict) and "source" in item for item in result):
            return result
        result = "".join(
            item.get("text", "") if isinstance(item, dict) else str(item) for item in result
        )
    if isinstance(result, str):
        try:
            result = json.loads(result)
        except ValueError:
            return []
    if isinstance(result, dict) and isinstance(result.get("result"), list):
        result = result["result"]
    if isinstance(result, list):
        return [item for item in result if isinstance(item, dict) and "source" in item]
    return []


@api.get("/documents", response_model=list[DocumentInfo])
async def list_documents(services: ServicesDep) -> list[DocumentInfo]:
    """Indexed documents, via the MCP tool `list_documents`."""
    tool = services.tools.get(LIST_DOCUMENTS)
    if tool is None:
        raise HTTPException(
            status.HTTP_503_SERVICE_UNAVAILABLE,
            "Der MCP-Server bietet kein Tool list_documents an.",
        )
    try:
        result = await tool.ainvoke(
            {
                "name": LIST_DOCUMENTS,
                "args": {},
                "id": f"api_{uuid.uuid4().hex}",
                "type": "tool_call",
            }
        )
    except Exception as exc:
        logger.warning("list_documents failed: %r", exc)
        raise HTTPException(
            status.HTTP_502_BAD_GATEWAY,
            "Die Dokumentliste konnte nicht vom MCP-Server geladen werden.",
        ) from exc
    return [DocumentInfo.model_validate(item) for item in documents_from_tool_result(result)]


# --- health -------------------------------------------------------------------------------------


@router.get("/health", tags=["health"])
async def health(services: ServicesDep) -> JSONResponse:
    """Readiness without auth: the MCP server answers `/health`, which itself checks Qdrant."""
    body: dict[str, Any] = {"status": "ok", "api": "ok", "mcp": "ok", "qdrant": "unknown"}
    try:
        response = await services.http.get(services.mcp_health_url, timeout=HEALTH_TIMEOUT_SECONDS)
    except httpx.HTTPError as exc:
        logger.warning("Health: MCP server not reachable: %r", exc)
        body.update(status="degraded", mcp="unreachable", error=type(exc).__name__)
        return JSONResponse(body, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)

    try:
        mcp_body = response.json()
    except ValueError:
        mcp_body = {}
    if not isinstance(mcp_body, dict):
        mcp_body = {}
    body["qdrant"] = mcp_body.get("qdrant", "unknown")
    if "collection" in mcp_body:
        body["collection"] = mcp_body["collection"]
    if response.status_code != status.HTTP_200_OK or mcp_body.get("status") != "ok":
        body["status"] = "degraded"
        if response.status_code != status.HTTP_200_OK and "qdrant" not in mcp_body:
            body["mcp"] = f"error (HTTP {response.status_code})"
        return JSONResponse(body, status_code=status.HTTP_503_SERVICE_UNAVAILABLE)
    return JSONResponse(body)
