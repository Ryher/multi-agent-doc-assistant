"""Fake chat model and fake document tools for the agent-graph tests (no network, no API key)."""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from typing import Any

from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, Field

_ids = itertools.count(1)


class ScriptedChatModel(BaseChatModel):
    """Chat model that replays scripted replies and records every request.

    - `responses`: replies for plain/tool-calling calls, consumed in order. An entry may be an
      `AIMessage`, a string, or a callable that receives the input messages.
    - `structured`: replies for `with_structured_output`, keyed by schema class name
      (e.g. `{"RouteDecision": [...], "Grade": [...]}`), consumed in order per schema.
    """

    responses: list[Any] = Field(default_factory=list)
    structured: dict[str, list[Any]] = Field(default_factory=dict)
    calls: list[list[BaseMessage]] = Field(default_factory=list)
    structured_calls: dict[str, list[list[BaseMessage]]] = Field(default_factory=dict)
    bound_tools: list[str] = Field(default_factory=list)

    @property
    def _llm_type(self) -> str:
        return "scripted-fake"

    def _generate(
        self,
        messages: list[BaseMessage],
        stop: list[str] | None = None,
        run_manager: CallbackManagerForLLMRun | None = None,
        **kwargs: Any,
    ) -> ChatResult:
        self.calls.append(list(messages))
        if not self.responses:
            raise AssertionError(
                f"ScriptedChatModel: no scripted reply left (call {len(self.calls)})"
            )
        reply = self.responses.pop(0)
        if callable(reply):
            reply = reply(list(messages))
        if isinstance(reply, str):
            reply = AIMessage(reply)
        return ChatResult(generations=[ChatGeneration(message=reply)])

    def bind_tools(self, tools: Sequence[Any], **kwargs: Any) -> Runnable:
        self.bound_tools = [getattr(tool, "name", str(tool)) for tool in tools]
        return self

    def with_structured_output(self, schema: Any, **kwargs: Any) -> Runnable:
        name = schema.__name__

        def reply(messages: list[BaseMessage]) -> BaseModel:
            self.structured_calls.setdefault(name, []).append(list(messages))
            queue = self.structured.get(name) or []
            if not queue:
                raise AssertionError(f"ScriptedChatModel: no scripted {name} left")
            value = queue.pop(0)
            return value if isinstance(value, schema) else schema.model_validate(value)

        return RunnableLambda(reply)


def tool_calls(*queries: str | dict[str, Any], name: str = "search_documents") -> AIMessage:
    """An AIMessage that calls `name` once per query (string = `{"query": ...}`)."""
    calls = []
    for query in queries:
        args = {"query": query} if isinstance(query, str) else query
        calls.append({"name": name, "args": args, "id": f"call_{next(_ids)}", "type": "tool_call"})
    return AIMessage(content="", tool_calls=calls)


def hit(
    chunk_id: str,
    score: float = 0.5,
    *,
    source: str = "ACME_2022_10K.pdf",
    page: int = 1,
    text: str | None = None,
) -> dict[str, Any]:
    """A search hit shaped like SPEC section 6 `search_documents` output."""
    return {
        "chunk_id": chunk_id,
        "source": source,
        "page": page,
        "text": text if text is not None else f"Passage {chunk_id}.",
        "score": score,
    }


class FakeSearch:
    """Fake `search_documents`: returns hits per query (or a default) and records queries."""

    def __init__(
        self,
        hits_by_query: dict[str, list[dict[str, Any]]] | None = None,
        default: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.hits_by_query = hits_by_query or {}
        self.default = default if default is not None else []
        self.error = error
        self.queries: list[str] = []

    def as_tool(self) -> BaseTool:
        async def search_documents(
            query: str, top_k: int = 5, source: str | None = None
        ) -> list[dict[str, Any]]:
            """Search the company documents; returns chunks with source, page and score."""
            self.queries.append(query)
            if self.error is not None:
                raise self.error
            return self.hits_by_query.get(query, self.default)[:top_k]

        return StructuredTool.from_function(coroutine=search_documents)


def fake_list_documents() -> BaseTool:
    async def list_documents() -> list[dict[str, Any]]:
        """List the indexed documents."""
        return [{"source": "ACME_2022_10K.pdf", "pages": 120, "chunks": 800, "indexed_at": "x"}]

    return StructuredTool.from_function(coroutine=list_documents)
