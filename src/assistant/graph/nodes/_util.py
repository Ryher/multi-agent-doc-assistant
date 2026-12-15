"""Small helpers shared by the graph nodes."""

from collections.abc import Sequence

from langchain_core.messages import AnyMessage, HumanMessage


def last_user_text(messages: Sequence[AnyMessage]) -> str:
    """Text of the latest user message, or an empty string if there is none."""
    for message in reversed(messages):
        if isinstance(message, HumanMessage):
            return message.text
    return ""
