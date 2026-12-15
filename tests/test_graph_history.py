"""Earlier answers are shown to the models without their `[n]` citation markers."""

from langchain_core.messages import AIMessage, HumanMessage

from assistant.graph.nodes._util import conversation_for_prompt, strip_citations


def test_strip_citations_removes_single_and_adjacent_markers() -> None:
    text = "Net sales were $34,229 million [7]. Down 3.2% [1][12] from 2021."
    assert strip_citations(text) == "Net sales were $34,229 million. Down 3.2% from 2021."


def test_strip_citations_keeps_other_brackets() -> None:
    assert strip_citations("See note [a] and (2022).") == "See note [a] and (2022)."


def test_conversation_for_prompt_cleans_only_ai_messages_and_keeps_kwargs() -> None:
    answer = AIMessage(
        content="Revenue was $10 billion [3].",
        additional_kwargs={"sources": [{"n": 3}], "grounded": True},
    )
    question = HumanMessage(content="What does [3] mean?")
    cleaned = conversation_for_prompt([question, answer])

    assert cleaned[0] is question
    assert cleaned[1].content == "Revenue was $10 billion."
    assert cleaned[1].additional_kwargs == answer.additional_kwargs
    # The stored history is untouched.
    assert answer.content == "Revenue was $10 billion [3]."
