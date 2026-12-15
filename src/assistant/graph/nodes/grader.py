"""Grader node: checks that every claim of the draft is supported by the evidence."""

import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import HumanMessage, SystemMessage

from assistant.graph.nodes._util import last_user_text
from assistant.graph.nodes.answer import final_answer_message
from assistant.graph.prompts import GRADER_INPUT, GRADER_SYSTEM, format_evidence
from assistant.graph.state import AgentState, Grade

logger = logging.getLogger(__name__)

# SPEC section 4.1 / acceptance criterion 6: never more than two research rounds per question.
MAX_RESEARCH_ROUNDS = 2

GraderNode = Callable[[AgentState], Awaitable[dict[str, Any]]]


def is_final(grade: Grade | None, iterations: int) -> bool:
    """True if the turn ends after grading (accepted, or the retry budget is used up)."""
    return (grade is not None and grade.grounded) or iterations >= MAX_RESEARCH_ROUNDS


def make_grader_node(fast_model: BaseChatModel) -> GraderNode:
    """Build the grader node. On the last pass it publishes the draft as the final answer."""
    checker = fast_model.with_structured_output(Grade, method="json_schema")

    async def grader(state: AgentState) -> dict[str, Any]:
        draft = state.get("draft") or ""
        prompt = GRADER_INPUT.format(
            question=last_user_text(state["messages"]),
            evidence=format_evidence(state.get("evidence") or []),
            draft=draft,
        )
        grade = await checker.ainvoke([SystemMessage(GRADER_SYSTEM), HumanMessage(prompt)])
        if not isinstance(grade, Grade):
            grade = Grade.model_validate(grade)
        iterations = state.get("iterations", 0)
        logger.info(
            "Grade after round %d: grounded=%s, unsupported=%s",
            iterations,
            grade.grounded,
            grade.unsupported_claims,
        )

        update: dict[str, Any] = {"grade": grade}
        if is_final(grade, iterations):
            update["grounded"] = grade.grounded
            update["messages"] = [final_answer_message(draft, state, grounded=grade.grounded)]
        return update

    return grader
