"""Tests of the research node: tool-call cap, evidence dedup, tool-result normalization."""

import json

import pytest
from graph_fakes import FakeSearch, ScriptedChatModel, fake_list_documents, hit, tool_calls
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_core.tools import StructuredTool

from assistant.graph.nodes.research import (
    MAX_TOOL_CALLS,
    evidence_from_tool_result,
    make_research_node,
    merge_evidence,
)
from assistant.graph.prompts import RESEARCH_MUST_SEARCH, RESEARCH_SYSTEM
from assistant.graph.state import Evidence, Grade


def state(question: str = "What was ACME's revenue?", **overrides):
    return {
        "messages": [HumanMessage(question)],
        "route": "research",
        "evidence": [],
        "draft": None,
        "grade": None,
        "iterations": 0,
        "grounded": None,
        **overrides,
    }


def tool_results(request) -> list[ToolMessage]:
    return [m for m in request if isinstance(m, ToolMessage)]


# --- tool-call cap ------------------------------------------------------------------------------


async def test_cap_applies_to_parallel_calls_in_one_message():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(responses=[tool_calls("a", "b", "c", "d"), "should not be asked"])
    node = make_research_node(model, [search.as_tool()])

    update = await node(state())

    assert MAX_TOOL_CALLS == 3
    assert search.queries == ["a", "b", "c"]
    assert len(model.calls) == 1  # budget used up: no further model call
    assert update["iterations"] == 1


async def test_cap_applies_across_model_turns():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(
        responses=[tool_calls("a", "b"), tool_calls("c", "d"), "should not be asked"]
    )
    node = make_research_node(model, [search.as_tool()])

    await node(state())

    assert search.queries == ["a", "b", "c"]
    assert len(model.calls) == 2


async def test_cap_is_configurable():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(responses=[tool_calls("a", "b", "c"), "should not be asked"])
    node = make_research_node(model, [search.as_tool()], max_tool_calls=2)

    await node(state())

    assert search.queries == ["a", "b"]
    assert len(model.calls) == 1


async def test_loop_stops_when_model_stops_calling_tools():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(responses=[tool_calls("a"), "Found what I need."])
    node = make_research_node(model, [search.as_tool()])

    update = await node(state())

    assert search.queries == ["a"]
    assert len(model.calls) == 2
    results = tool_results(model.calls[1])
    assert len(results) == 1
    assert json.loads(results[0].content)[0]["chunk_id"] == "c1"
    assert [e.chunk_id for e in update["evidence"]] == ["c1"]


# --- prompt / retry -----------------------------------------------------------------------------


async def test_first_round_prompt_has_system_and_conversation_only():
    model = ScriptedChatModel(responses=[tool_calls("ACME revenue 2021"), "Done."])
    node = make_research_node(model, [FakeSearch().as_tool()])

    update = await node(state("Und 2021?"))

    request = model.calls[0]
    assert request[0].content == RESEARCH_SYSTEM.format(max_tool_calls=MAX_TOOL_CALLS)
    assert "English" in request[0].content
    assert [m.content for m in request[1:]] == ["Und 2021?"]
    assert update == {"evidence": [], "iterations": 1}


async def test_retry_round_uses_grader_feedback_and_keeps_evidence():
    search = FakeSearch({"ACME net revenue 2022": [hit("new", 0.6)]})
    model = ScriptedChatModel(responses=[tool_calls("ACME net revenue 2022"), "Done."])
    node = make_research_node(model, [search.as_tool()])
    grade = Grade(
        grounded=False,
        unsupported_claims=["Net revenue grew 10%."],
        suggested_query="ACME net revenue 2022",
    )
    old = Evidence(**hit("old", 0.9))

    update = await node(state(grade=grade, iterations=1, evidence=[old]))

    feedback = model.calls[0][-1]
    assert isinstance(feedback, HumanMessage)
    assert "- Net revenue grew 10%." in feedback.content
    assert "ACME net revenue 2022" in feedback.content
    assert update["iterations"] == 2
    assert [e.chunk_id for e in update["evidence"]] == ["old", "new"]


# --- no search without a search -----------------------------------------------------------------


async def test_reprompts_once_when_model_does_not_search():
    search = FakeSearch({"ACME revenue 2022": [hit("c1", 0.8)]})
    model = ScriptedChatModel(
        responses=["The revenue was about $5bn.", tool_calls("ACME revenue 2022"), "Done."]
    )
    node = make_research_node(model, [search.as_tool()])

    update = await node(state("Wie hoch war der Umsatz 2022?"))

    second_request = model.calls[1]
    assert second_request[-2].content == "The revenue was about $5bn."
    assert second_request[-1].content == RESEARCH_MUST_SEARCH
    assert search.queries == ["ACME revenue 2022"]
    assert [e.chunk_id for e in update["evidence"]] == ["c1"]


async def test_reprompt_counts_tool_calls_against_cap():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(responses=["No search.", tool_calls("a", "b", "c", "d")])
    node = make_research_node(model, [search.as_tool()])

    await node(state())

    assert search.queries == ["a", "b", "c"]
    assert len(model.calls) == 2


async def test_fallback_search_with_user_message_when_reprompt_fails():
    question = "Wie hoch war der Umsatz 2022?"
    search = FakeSearch({question: [hit("f1", 0.6, page=9)]})
    model = ScriptedChatModel(responses=["", "I would rather not search."])
    node = make_research_node(model, [search.as_tool()])

    update = await node(state(question))

    assert len(model.calls) == 2  # one re-prompt only
    assert model.calls[1][-1].content == RESEARCH_MUST_SEARCH
    assert isinstance(model.calls[1][-2], HumanMessage)  # empty reply not echoed back
    assert search.queries == [question]
    assert [(e.chunk_id, e.page) for e in update["evidence"]] == [("f1", 9)]


async def test_fallback_search_counts_against_cap():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(
        responses=[tool_calls({}, name="list_documents"), tool_calls({}, name="list_documents")]
    )
    node = make_research_node(model, [search.as_tool(), fake_list_documents()], max_tool_calls=2)

    update = await node(state())

    # Budget used up by list_documents: no fallback beyond the cap.
    assert search.queries == []
    assert update["evidence"] == []


async def test_fallback_after_other_tool_and_no_search():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(
        responses=[tool_calls({}, name="list_documents"), "Done.", "Still done."]
    )
    node = make_research_node(model, [search.as_tool(), fake_list_documents()])

    update = await node(state("Question?"))

    assert len(model.calls) == 3
    assert search.queries == ["Question?"]
    assert [e.chunk_id for e in update["evidence"]] == ["c1"]


# --- tool errors --------------------------------------------------------------------------------


async def test_failing_tool_is_reported_to_model_and_round_continues():
    search = FakeSearch(error=RuntimeError("qdrant down"))
    model = ScriptedChatModel(responses=[tool_calls("a"), "Search failed."])
    node = make_research_node(model, [search.as_tool()])

    update = await node(state())

    result = tool_results(model.calls[1])[0]
    assert result.status == "error"
    assert "qdrant down" in result.content
    assert update["evidence"] == []


async def test_unknown_tool_is_reported_and_counts_against_cap():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(
        responses=[tool_calls("x", name="delete_everything"), tool_calls("a", "b", "c")]
    )
    node = make_research_node(model, [search.as_tool()])

    await node(state())

    first_result = tool_results(model.calls[1])[0]
    assert first_result.status == "error"
    assert "unknown tool" in first_result.content
    assert search.queries == ["a", "b"]


async def test_other_tools_are_bound_but_add_no_evidence():
    search = FakeSearch(default=[hit("c1")])
    model = ScriptedChatModel(
        responses=[tool_calls({}, name="list_documents"), tool_calls("a"), "Done."]
    )
    node = make_research_node(model, [search.as_tool(), fake_list_documents()])

    update = await node(state())

    assert model.bound_tools == ["search_documents", "list_documents"]
    assert [e.chunk_id for e in update["evidence"]] == ["c1"]


# --- dedup --------------------------------------------------------------------------------------


async def test_evidence_deduplicated_by_chunk_id_keeping_best_score():
    search = FakeSearch(
        {
            "a": [hit("c1", 0.5), hit("c2", 0.7)],
            "b": [hit("c1", 0.9), hit("c3", 0.6)],
        }
    )
    model = ScriptedChatModel(responses=[tool_calls("a", "b"), "Done."])
    node = make_research_node(model, [search.as_tool()])

    update = await node(state())

    assert [(e.chunk_id, e.score) for e in update["evidence"]] == [
        ("c1", 0.9),
        ("c2", 0.7),
        ("c3", 0.6),
    ]


def test_merge_evidence_keeps_existing_when_better():
    existing = [Evidence(**hit("c1", 0.9))]
    new = [Evidence(**hit("c1", 0.2)), Evidence(**hit("c2", 0.5))]

    merged = merge_evidence(existing, new)

    assert [(e.chunk_id, e.score) for e in merged] == [("c1", 0.9), ("c2", 0.5)]


# --- normalization ------------------------------------------------------------------------------

HITS = [hit("c1", 0.9, page=3), hit("c2", 0.4, page=5)]


@pytest.mark.parametrize(
    "result",
    [
        pytest.param(HITS, id="list-of-dicts"),
        pytest.param(json.dumps(HITS), id="json-string"),
        pytest.param({"result": HITS}, id="result-wrapper"),
        pytest.param([{"type": "text", "text": json.dumps(h)} for h in HITS], id="block-per-hit"),
        pytest.param([{"type": "text", "text": json.dumps(HITS)}], id="one-block-with-list"),
        pytest.param(
            ([{"type": "text", "text": "ignored"}], {"structured_content": {"result": HITS}}),
            id="content-and-artifact",
        ),
        pytest.param(
            ([{"type": "text", "text": json.dumps(h)} for h in HITS], None),
            id="content-and-no-artifact",
        ),
        pytest.param(
            ToolMessage(
                content=[{"type": "text", "text": json.dumps(h)} for h in HITS],
                tool_call_id="1",
                artifact={"structured_content": {"result": HITS}},
            ),
            id="tool-message-artifact-not-double-counted",
        ),
        pytest.param(ToolMessage(content=json.dumps(HITS), tool_call_id="1"), id="tool-message"),
    ],
)
def test_normalizes_tool_result_shapes(result):
    evidence = evidence_from_tool_result(result)

    assert [(e.chunk_id, e.page, e.score) for e in evidence] == [("c1", 3, 0.9), ("c2", 5, 0.4)]
    assert all(e.source == "ACME_2022_10K.pdf" for e in evidence)


@pytest.mark.parametrize(
    "result",
    [
        None,
        "",
        "Error: no index",
        "[]",
        [],
        [{"type": "text", "text": "No results."}],
        [{"source": "a.pdf", "pages": 3, "chunks": 9, "indexed_at": "x"}],  # list_documents
        {"unexpected": True},
    ],
)
def test_non_hit_results_yield_no_evidence(result):
    assert evidence_from_tool_result(result) == []


def test_malformed_hits_are_skipped():
    broken = {"chunk_id": "x", "source": "a.pdf", "text": "no page", "score": 0.1}

    assert [e.chunk_id for e in evidence_from_tool_result([broken, hit("ok")])] == ["ok"]


async def test_mcp_style_tool_with_content_and_artifact():
    """Mimics langchain-mcp-adapters: text blocks as content, structuredContent as artifact."""

    async def search_documents(query: str, top_k: int = 5):
        """Search."""
        blocks = [{"type": "text", "text": json.dumps(h)} for h in HITS]
        return blocks, {"structured_content": {"result": HITS}}

    tool = StructuredTool.from_function(
        coroutine=search_documents, response_format="content_and_artifact"
    )
    model = ScriptedChatModel(responses=[tool_calls("a"), "Done."])
    node = make_research_node(model, [tool])

    update = await node(state())

    assert [e.chunk_id for e in update["evidence"]] == ["c1", "c2"]
    assert isinstance(model.calls[1][1], HumanMessage)
    assert isinstance(model.calls[1][2], AIMessage)
