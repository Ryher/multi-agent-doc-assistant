"""Answer node: writes the reply, from numbered evidence (research) or the conversation (direct)."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage

from assistant.graph.nodes._util import conversation_for_prompt
from assistant.graph.prompts import (
    ANSWER_DIRECT_SYSTEM,
    ANSWER_NO_EVIDENCE,
    ANSWER_RESEARCH_SYSTEM,
    format_evidence,
)
from assistant.graph.state import AgentState, numbered_sources

logger = logging.getLogger(__name__)

AnswerNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


def final_answer_message(text: str, state: AgentState, *, grounded: bool) -> AIMessage:
    """The answer as it is stored in the thread history.

    Sources and the grounded flag ride along in `additional_kwargs` (not sent to Claude) so the
    API can show them for earlier turns of a thread.
    """
    return AIMessage(
        content=text,
        additional_kwargs={
            "sources": numbered_sources(state.get("evidence") or []),
            "grounded": grounded,
        },
    )


def make_answer_node(model: BaseChatModel) -> AnswerNode:
    """Build the answer node."""

    async def answer(state: AgentState) -> dict[str, Any]:
        if state.get("route") == "direct":
            response = await model.ainvoke(
                [SystemMessage(ANSWER_DIRECT_SYSTEM), *conversation_for_prompt(state["messages"])]
            )
            text = response.text
            # Nothing to check against documents: the draft is final right away.
            return {
                "draft": text,
                "grounded": True,
                "messages": [final_answer_message(text, state, grounded=True)],
            }

        evidence = state.get("evidence") or []
        messages: list[BaseMessage] = [
            SystemMessage(ANSWER_RESEARCH_SYSTEM.format(evidence=format_evidence(evidence))),
            *conversation_for_prompt(state["messages"]),
        ]
        if not evidence:
            messages.append(HumanMessage(ANSWER_NO_EVIDENCE))
        response = await model.ainvoke(messages)
        logger.info("Draft answer written from %d evidence items", len(evidence))
        # Only a draft: the grader decides whether it becomes the final answer.
        return {"draft": response.text}

    return answer
