"""Wires the nodes into the agent graph (SPEC section 4.1).

```
START -> router --(direct)----------------------> answer -> END
           +--(research)-> research -> answer -> grader --(grounded)--> END
                              ^                    |
                              +--(gap, < 2 rounds)-+   (gap, 2 rounds) -> END, grounded=False
```

Models and tools are injected, so tests run with fakes and without an MCP server.
"""

from collections.abc import Sequence
from typing import Literal

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph

from assistant.graph.nodes import (
    make_answer_node,
    make_grader_node,
    make_research_node,
    make_router_node,
)
from assistant.graph.nodes.grader import is_final
from assistant.graph.state import AgentState

# Stable node names; the API maps them to SSE `status` events.
ROUTER = "router"
RESEARCH = "research"
ANSWER = "answer"
GRADER = "grader"
NODE_NAMES = (ROUTER, RESEARCH, ANSWER, GRADER)


def _after_router(state: AgentState) -> Literal["research", "answer"]:
    return RESEARCH if state.get("route") == "research" else ANSWER


def _after_answer(state: AgentState) -> Literal["grader", "__end__"]:
    return GRADER if state.get("route") == "research" else END


def _after_grader(state: AgentState) -> Literal["research", "__end__"]:
    return END if is_final(state.get("grade"), state.get("iterations", 0)) else RESEARCH


def build_graph(
    model: BaseChatModel,
    fast_model: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver | None = None,
) -> CompiledStateGraph:
    """Build and compile the agent graph.

    Args:
        model: Main model (research, answer).
        fast_model: Fast model (router, grader).
        tools: Document tools, normally the MCP tools `search_documents` and `list_documents`.
        checkpointer: Keeps `messages` per `thread_id` across turns (e.g. `AsyncSqliteSaver`).
    """
    graph = StateGraph(AgentState)
    graph.add_node(ROUTER, make_router_node(fast_model))
    graph.add_node(RESEARCH, make_research_node(model, tools))
    graph.add_node(ANSWER, make_answer_node(model))
    graph.add_node(GRADER, make_grader_node(fast_model))

    graph.add_edge(START, ROUTER)
    graph.add_conditional_edges(ROUTER, _after_router, [RESEARCH, ANSWER])
    graph.add_edge(RESEARCH, ANSWER)
    graph.add_conditional_edges(ANSWER, _after_answer, [GRADER, END])
    graph.add_conditional_edges(GRADER, _after_grader, [RESEARCH, END])

    return graph.compile(checkpointer=checkpointer)
