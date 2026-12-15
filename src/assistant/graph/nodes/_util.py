"""Small helpers shared by the graph nodes."""

import re
from collections.abc import Sequence

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage

# One or more adjacent citation markers like "[3]" or "[2][5]", with the space before them.
_CITATIONS = re.compile(r"\s?(?:\[\d+\])+")


def strip_citations(text: str) -> str:
    """Remove `[n]` citation markers from a text."""
    return _CITATIONS.sub("", text)


def conversation_for_prompt(messages: Sequence[AnyMessage]) -> list[AnyMessage]:
    """The thread history as it is shown to a model in a new turn.

    Earlier answers carry `[n]` markers that point into *their* turn's evidence list. In a new
    turn the numbering starts over, so the old markers would point at unrelated passages and
    mislead the model (it "corrected" correct earlier citations). They are removed here; the
    stored history and the UI keep them.
    """
    cleaned: list[AnyMessage] = []
    for message in messages:
        if isinstance(message, AIMessage) and isinstance(message.content, str):
            message = message.model_copy(update={"content": strip_citations(message.content)})
        cleaned.append(message)
    return cleaned


def last_user_text(messages: Sequence[AnyMessage]) -> str:
    """Text of the latest user message, or an empty string if there is none."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""
