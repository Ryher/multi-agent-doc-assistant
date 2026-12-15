"""End-to-end tests of the agent graph with fake models and a fake search tool."""

import uuid

from graph_fakes import FakeSearch, ScriptedChatModel, hit, tool_calls
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langgraph.checkpoint.memory import InMemorySaver

from assistant.graph import NODE_NAMES, Grade, RouteDecision, build_graph, checkpoint_serde
from assistant.graph.prompts import ANSWER_NO_EVIDENCE, NO_EVIDENCE_TEXT

RESEARCH = RouteDecision(reason="needs documents", route="research")
DIRECT = RouteDecision(reason="small talk", route="direct")
OK = Grade(grounded=True, unsupported_claims=[], suggested_query=None)


def reject(query: str = "ACME revenue fiscal 2022") -> Grade:
    return Grade(grounded=False, unsupported_claims=["Revenue was $5bn."], suggested_query=query)


async def run(graph, question: str, thread_id: str | None = None):
    """Run one turn; return (final state, list of node names in execution order)."""
    config = {"configurable": {"thread_id": thread_id or str(uuid.uuid4())}}
    visited: list[str] = []
    async for update in graph.astream(
        {"messages": [HumanMessage(question)]}, config, stream_mode="updates"
    ):
        visited.extend(update)
    state = await graph.aget_state(config)
    return state.values, visited


def make(fast_structured, responses, search: FakeSearch | None = None, checkpointer=None):
    model = ScriptedChatModel(responses=responses)
    fast = ScriptedChatModel(structured=fast_structured)
    search = search or FakeSearch(default=[hit("c1", 0.9)])
    graph = build_graph(
        model, fast, [search.as_tool()], checkpointer or InMemorySaver(serde=checkpoint_serde())
    )
    return graph, model, fast, search


def ai_messages(state) -> list[AIMessage]:
    return [m for m in state["messages"] if isinstance(m, AIMessage)]


async def test_node_names_are_stable():
    graph, *_ = make({}, [])
    assert set(NODE_NAMES) <= set(graph.get_graph().nodes)


async def test_direct_route_answers_without_tools_or_grader():
    graph, model, fast, search = make({"RouteDecision": [DIRECT]}, ["Hallo! Wie kann ich helfen?"])

    state, visited = await run(graph, "Hallo!")

    assert visited == ["router", "answer"]
    assert search.queries == []
    assert "Grade" not in fast.structured_calls
    assert state["grounded"] is True
    assert [m.content for m in state["messages"]] == ["Hallo!", "Hallo! Wie kann ich helfen?"]
    # Direct answers get the direct prompt, not the evidence prompt.
    assert "<evidence>" not in model.calls[0][0].content


async def test_research_route_grounded_on_first_try():
    search = FakeSearch(
        {"ACME revenue 2022": [hit("c1", 0.9, page=42, text="Revenue was $5bn in 2022.")]}
    )
    graph, model, fast, _ = make(
        {"RouteDecision": [RESEARCH], "Grade": [OK]},
        [tool_calls("ACME revenue 2022"), "Found it.", "Revenue was $5bn [1]."],
        search,
    )

    state, visited = await run(graph, "Wie hoch war der Umsatz von ACME 2022?")

    assert visited == ["router", "research", "answer", "grader"]
    assert search.queries == ["ACME revenue 2022"]
    assert model.bound_tools == ["search_documents"]
    assert state["iterations"] == 1
    assert state["grounded"] is True
    assert [e.chunk_id for e in state["evidence"]] == ["c1"]
    # History holds only the question and the final answer (no tool traffic, no drafts).
    assert len(state["messages"]) == 2
    final = state["messages"][-1]
    assert isinstance(final, AIMessage) and final.content == "Revenue was $5bn [1]."
    assert final.additional_kwargs["grounded"] is True
    assert final.additional_kwargs["sources"] == [
        {"n": 1, "source": "ACME_2022_10K.pdf", "page": 42, "text": "Revenue was $5bn in 2022."}
    ]
    # The answer prompt numbers the evidence like the sources payload.
    answer_system = model.calls[2][0]
    assert isinstance(answer_system, SystemMessage)
    assert '<passage n="1" source="ACME_2022_10K.pdf" page="42">' in answer_system.content
    # The grader sees question, evidence and draft.
    grader_input = fast.structured_calls["Grade"][0][-1].content
    assert "Wie hoch war der Umsatz" in grader_input
    assert "Revenue was $5bn in 2022." in grader_input
    assert "Revenue was $5bn [1]." in grader_input


async def test_grader_rejects_once_then_second_round_succeeds():
    search = FakeSearch(
        {
            "ACME sales": [hit("c1", 0.4)],
            "ACME revenue fiscal 2022": [hit("c2", 0.8, page=7)],
        }
    )
    graph, model, fast, _ = make(
        {"RouteDecision": [RESEARCH], "Grade": [reject(), OK]},
        [
            tool_calls("ACME sales"),
            "Done.",
            "Draft one [1].",
            tool_calls("ACME revenue fiscal 2022"),
            "Done.",
            "Draft two [1][2].",
        ],
        search,
    )

    state, visited = await run(graph, "What was ACME's revenue in 2022?")

    assert visited == ["router", *["research", "answer", "grader"] * 2]
    assert search.queries == ["ACME sales", "ACME revenue fiscal 2022"]
    assert state["iterations"] == 2
    assert state["grounded"] is True
    # Evidence of both rounds, best score first.
    assert [e.chunk_id for e in state["evidence"]] == ["c2", "c1"]
    # The retry uses the grader's feedback.
    retry_request = model.calls[3]
    feedback = retry_request[-1]
    assert isinstance(feedback, HumanMessage)
    assert "ACME revenue fiscal 2022" in feedback.content
    assert "Revenue was $5bn." in feedback.content
    # Only the final draft lands in the history.
    assert [m.content for m in ai_messages(state)] == ["Draft two [1][2]."]


async def test_grader_rejects_twice_ends_ungrounded_after_two_rounds():
    graph, model, fast, search = make(
        {"RouteDecision": [RESEARCH], "Grade": [reject(), reject("other query")]},
        [
            tool_calls("q1"),
            "Done.",
            "Draft one.",
            tool_calls("q2"),
            "Done.",
            "Draft two.",
        ],
    )

    state, visited = await run(graph, "What was ACME's revenue in 2022?")

    assert visited.count("research") == 2
    assert visited.count("grader") == 2
    assert visited[-1] == "grader"
    assert state["iterations"] == 2
    assert state["grounded"] is False
    assert state["grade"].grounded is False
    final = state["messages"][-1]
    assert final.content == "Draft two."
    assert final.additional_kwargs["grounded"] is False
    assert len(ai_messages(state)) == 1
    assert model.responses == []  # every scripted reply used, no third round


async def test_empty_evidence_tells_answer_model_nothing_was_found():
    graph, model, fast, search = make(
        {"RouteDecision": [RESEARCH], "Grade": [OK]},
        [
            tool_calls("ACME CEO favourite colour"),
            "Nothing found.",
            "Dazu habe ich nichts gefunden.",
        ],
        FakeSearch(default=[]),
    )

    state, visited = await run(graph, "Was ist die Lieblingsfarbe des CEO?")

    assert visited == ["router", "research", "answer", "grader"]
    assert state["evidence"] == []
    answer_request = model.calls[2]
    assert NO_EVIDENCE_TEXT in answer_request[0].content
    assert answer_request[-1].content == ANSWER_NO_EVIDENCE
    assert state["messages"][-1].content == "Dazu habe ich nichts gefunden."
    assert state["messages"][-1].additional_kwargs["sources"] == []
    assert state["grounded"] is True


async def test_per_turn_fields_reset_and_history_kept_across_turns():
    search = FakeSearch({"q1": [hit("c1", 0.9)], "q2": [hit("c9", 0.7)]})
    graph, model, fast, _ = make(
        {"RouteDecision": [RESEARCH, RESEARCH, DIRECT], "Grade": [reject(), reject(), OK]},
        [
            # turn 1: two rejected rounds
            tool_calls("q1"),
            "Done.",
            "Answer one.",
            tool_calls("q1"),
            "Done.",
            "Answer one again.",
            # turn 2: grounded on first try
            tool_calls("q2"),
            "Done.",
            "Answer two [1].",
            # turn 3: direct
            "Gern geschehen!",
        ],
        search,
    )
    thread = "thread-1"

    first, _ = await run(graph, "First question?", thread)
    assert first["iterations"] == 2 and first["grounded"] is False

    second, visited = await run(graph, "And the follow-up?", thread)
    assert visited == ["router", "research", "answer", "grader"]
    assert second["iterations"] == 1
    assert second["grounded"] is True
    assert [e.chunk_id for e in second["evidence"]] == ["c9"]  # turn-1 evidence is gone
    assert [m.content for m in second["messages"]] == [
        "First question?",
        "Answer one again.",
        "And the follow-up?",
        "Answer two [1].",
    ]
    # Research of turn 2 saw the earlier conversation (to resolve the follow-up) and no retry note.
    research_request = model.calls[6]
    assert [m.content for m in research_request[1:]] == [
        "First question?",
        "Answer one again.",
        "And the follow-up?",
    ]

    third, visited = await run(graph, "Danke!", thread)
    assert visited == ["router", "answer"]
    assert third["evidence"] == []
    assert third["grade"] is None
    assert third["iterations"] == 0
    assert third["grounded"] is True
    assert len(third["messages"]) == 6
    # The router of turn 3 saw the full history.
    assert len(fast.structured_calls["RouteDecision"][2]) == 1 + 5


async def test_checkpoint_restores_state_types_without_serializer_warnings(caplog):
    graph, *_ = make(
        {"RouteDecision": [RESEARCH], "Grade": [OK]},
        [tool_calls("q"), "Done.", "Answer [1]."],
    )

    with caplog.at_level("WARNING"):
        state, _ = await run(graph, "Question?")

    assert type(state["evidence"][0]).__name__ == "Evidence"
    assert type(state["grade"]).__name__ == "Grade"
    assert "unregistered type" not in caplog.text
