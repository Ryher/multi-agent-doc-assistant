"""Router node: decides whether the latest user message needs a document search."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage

from assistant.graph.nodes._util import conversation_for_prompt
from assistant.graph.prompts import ROUTER_SYSTEM
from assistant.graph.state import AgentState, RouteDecision

logger = logging.getLogger(__name__)

RouterNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


def make_router_node(fast_model: BaseChatModel) -> RouterNode:
    """Build the router node. It also resets the per-turn fields of the state."""
    classifier = fast_model.with_structured_output(RouteDecision, method="json_schema")

    async def router(state: AgentState) -> dict[str, Any]:
        decision = await classifier.ainvoke(
            [SystemMessage(ROUTER_SYSTEM), *conversation_for_prompt(state["messages"])]
        )
        if not isinstance(decision, RouteDecision):
            decision = RouteDecision.model_validate(decision)
        logger.info("Route: %s (%s)", decision.route, decision.reason)
        return {
            "route": decision.route,
            # Start of a new turn: forget everything from the previous one.
            "evidence": [],
            "draft": None,
            "grade": None,
            "iterations": 0,
            "grounded": None,
        }

    return router
