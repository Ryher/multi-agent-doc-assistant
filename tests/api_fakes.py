"""Helpers for the API tests: a streaming fake chat model, an app factory and an SSE parser."""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from typing import Any

import httpx
from graph_fakes import FakeSearch, ScriptedChatModel, fake_list_documents, hit
from langchain_core.callbacks import AsyncCallbackManagerForLLMRun
from langchain_core.messages import AIMessage, AIMessageChunk, BaseMessage
from langchain_core.outputs import ChatGenerationChunk
from langchain_core.tools import BaseTool
from langgraph.checkpoint.memory import InMemorySaver

from assistant.api.main import create_app
from assistant.config import Settings
from assistant.graph import build_graph, checkpoint_serde

API_KEY = "test-key"
AUTH = {"X-API-Key": API_KEY}


class StreamingScriptedChatModel(ScriptedChatModel):
    """`ScriptedChatModel` that streams text replies word by word (like Claude does).

    LangGraph's `astream_events` only reports `on_chat_model_stream` for models that stream.
    """

    async def _astream(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: AsyncCallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> AsyncIterator[ChatGenerationChunk]:
        reply = self._generate(messages, stop, None, **kwargs).generations[0].message
        assert isinstance(reply, AIMessage)
        if reply.tool_calls:
            yield ChatGenerationChunk(
                message=AIMessageChunk(
                    content="",
                    tool_call_chunks=[
                        {
                            "name": call["name"],
                            "args": json.dumps(call["args"]),
                            "id": call["id"],
                            "index": index,
                            "type": "tool_call_chunk",
                        }
                        for index, call in enumerate(reply.tool_calls)
                    ],
                )
            )
            return
        for piece in re.findall(r"\S+\s*|\s+", reply.text):
            yield ChatGenerationChunk(message=AIMessageChunk(content=piece))


def make_graph(
    fast_structured: dict[str, list[Any]],
    responses: list[Any],
    search: FakeSearch | None = None,
):
    """Real agent graph with scripted (streaming) models and a fake search tool."""
    model = StreamingScriptedChatModel(responses=responses)
    fast = ScriptedChatModel(structured=fast_structured)
    search = search or FakeSearch(default=[hit("c1", 0.9, page=3, text="Revenue was $5bn.")])
    tools = [search.as_tool(), fake_list_documents()]
    graph = build_graph(model, fast, tools, InMemorySaver(serde=checkpoint_serde()))
    return graph, tools, model, fast


def make_app(
    graph,
    tools: Sequence[BaseTool] = (),
    *,
    api_key: str | None = API_KEY,
    health_handler=None,
):
    settings = Settings(_env_file=None, api_key=api_key, mcp_docs_url="http://mcp-docs:8001/mcp")
    transport = httpx.MockTransport(health_handler or (lambda request: httpx.Response(404)))
    return create_app(settings, graph=graph, tools=tools, health_transport=transport)


@asynccontextmanager
async def client_for(app) -> AsyncIterator[httpx.AsyncClient]:
    """HTTP client for `app` with its lifespan running (ASGITransport does not run it)."""
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        yield client


def parse_sse(body: str) -> list[tuple[str, Any]]:
    """(event, data) pairs of an SSE body; comment lines are skipped."""
    events = []
    for block in body.replace("\r\n", "\n").split("\n\n"):
        name, data = "message", []
        for line in block.split("\n"):
            if not line or line.startswith(":"):
                continue
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "event":
                name = value
            elif field == "data":
                data.append(value)
        if data:
            events.append((name, json.loads("\n".join(data))))
    return events
