"""State of the agent graph and the structured outputs of its nodes (SPEC section 4.3)."""

from typing import Annotated, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.graph.message import add_messages
from pydantic import BaseModel, Field

Route = Literal["research", "direct"]


class Evidence(BaseModel):
    """One document chunk found by `search_documents`."""

    chunk_id: str
    source: str = Field(description="File name relative to data/docs")
    page: int = Field(description="1-based page number")
    text: str
    score: float


class Grade(BaseModel):
    """Verdict of the grader on a draft answer."""

    grounded: bool = Field(
        description="True if every claim in the draft is supported by the evidence."
    )
    unsupported_claims: list[str] = Field(
        description="Claims of the draft that the evidence does not support (empty if grounded)."
    )
    suggested_query: str | None = Field(
        description=(
            "An English search query that would likely find the missing evidence, "
            "or null if no further search would help."
        )
    )


class RouteDecision(BaseModel):
    """Structured output of the router."""

    reason: str = Field(description="One short sentence explaining the decision.")
    route: Route = Field(
        description=(
            "'research' if answering needs information from the company documents, "
            "'direct' for small talk or questions about the conversation itself."
        )
    )


class AgentState(TypedDict):
    """Graph state. `messages` persists per thread; all other fields are reset every turn."""

    messages: Annotated[list[AnyMessage], add_messages]
    route: Route | None
    evidence: list[Evidence]
    draft: str | None
    grade: Grade | None
    iterations: int  # number of research rounds in this turn
    # Final verdict for this turn, for the API's `done` event (not in SPEC section 4.3):
    # grader verdict on the research route (False when the loop gave up), True for direct answers.
    grounded: bool | None


def numbered_sources(evidence: list[Evidence]) -> list[dict[str, object]]:
    """Sources payload matching the `[n]` markers of the answer (SPEC section 7.2 `sources`).

    The answer prompt numbers evidence in the same order, starting at 1.
    """
    return [
        {"n": n, "source": item.source, "page": item.page, "text": item.text}
        for n, item in enumerate(evidence, start=1)
    ]


def checkpoint_serde() -> JsonPlusSerializer:
    """Checkpoint serializer that explicitly allows the custom state types.

    LangGraph's default serializer only warns when it restores unregistered types such as
    `Evidence` and `Grade` and announces blocking them in a future version. Pass this as `serde=`
    to the checkpointer (e.g. `AsyncSqliteSaver(conn, serde=checkpoint_serde())`).
    """
    return JsonPlusSerializer(
        allowed_msgpack_modules=[(model.__module__, model.__name__) for model in (Evidence, Grade)]
    )
