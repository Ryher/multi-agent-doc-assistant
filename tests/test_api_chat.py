"""`POST /api/chat`: SSE event mapping, retry, errors, disconnects (SPEC section 7.2)."""

import asyncio
import uuid

import pytest
from api_fakes import (
    AUTH,
    StreamingScriptedChatModel,
    client_for,
    make_app,
    make_graph,
    parse_sse,
)
from graph_fakes import FakeSearch, ScriptedChatModel, hit, tool_calls
from langchain_core.messages import AIMessage, HumanMessage
from langgraph.checkpoint.memory import InMemorySaver

from assistant.api.services import load_tools_with_retry
from assistant.api.sse import (
    BUSY_MESSAGE,
    KEEPALIVE,
    RESEARCH_AGAIN_MESSAGE,
    _rollback_turn,
    discard_unanswered_turn,
    format_sse,
    graph_events,
    retry_reason,
    stream_until_disconnect,
)
from assistant.graph import Grade, RouteDecision, build_graph, checkpoint_serde

RESEARCH = RouteDecision(reason="needs documents", route="research")
DIRECT = RouteDecision(reason="small talk", route="direct")
OK = Grade(grounded=True, unsupported_claims=[], suggested_query=None)
REJECT = Grade(
    grounded=False, unsupported_claims=["Growth was 15%."], suggested_query="ACME growth 2022"
)


async def post_chat(app, message: str, thread_id: str | None = None):
    body = {"message": message}
    if thread_id is not None:
        body["thread_id"] = thread_id
    async with client_for(app) as client:
        response = await client.post("/api/chat", json=body, headers=AUTH)
    return response


def names(events):
    return [name for name, _ in events]


def tokens(events) -> str:
    return "".join(data["text"] for name, data in events if name == "token")


def statuses(events):
    return [(data["node"], data["message"]) for name, data in events if name == "status"]


# --- full runs through the real graph -----------------------------------------------------------


async def test_research_path_event_order_and_payloads():
    graph, tools, *_ = make_graph(
        {"RouteDecision": [RESEARCH], "Grade": [OK]},
        [tool_calls("ACME revenue 2022"), "Found it.", "Revenue was $5bn [1]."],
    )
    response = await post_chat(make_app(graph, tools), "Umsatz von ACME 2022?", "t-1")

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/event-stream")
    assert response.headers["cache-control"] == "no-cache"
    events = parse_sse(response.text)
    assert names(events) == [
        "status",
        "status",
        "status",
        *["token"] * 4,
        "status",
        "sources",
        "done",
    ]
    assert statuses(events) == [
        ("router", "Analysiere Frage …"),
        ("research", "Durchsuche Dokumente …"),
        ("answer", "Formuliere Antwort …"),
        ("grader", "Prüfe Antwort …"),
    ]
    # Only the answer node's tokens: the research model's "Found it." is not forwarded.
    assert tokens(events) == "Revenue was $5bn [1]."
    assert events[-2][1] == [
        {"n": 1, "source": "ACME_2022_10K.pdf", "page": 3, "text": "Revenue was $5bn."}
    ]
    assert events[-1] == ("done", {"thread_id": "t-1", "grounded": True})


async def test_retry_after_rejected_draft():
    graph, tools, *_ = make_graph(
        {"RouteDecision": [RESEARCH], "Grade": [REJECT, OK]},
        [
            tool_calls("ACME revenue"),
            "Done.",
            "Revenue was $5bn and grew 15% [1].",
            tool_calls("ACME growth 2022"),
            "Done.",
            "Revenue was $5bn [1].",
        ],
    )
    events = parse_sse((await post_chat(make_app(graph, tools), "Umsatz?")).text)

    order = [name for name in names(events) if name != "token"]
    assert order == [
        "status",  # router
        "status",  # research
        "status",  # answer
        "status",  # grader
        "retry",
        "status",  # research, round 2
        "status",  # answer
        "status",  # grader
        "sources",
        "done",
    ]
    retry_at = names(events).index("retry")
    assert tokens(events[:retry_at]) == "Revenue was $5bn and grew 15% [1]."
    assert tokens(events[retry_at:]) == "Revenue was $5bn [1]."
    assert "Growth was 15%." in events[retry_at][1]["reason"]
    assert statuses(events)[4] == ("research", RESEARCH_AGAIN_MESSAGE)
    assert events[-1][1]["grounded"] is True


async def test_grounded_false_after_two_rejected_rounds():
    graph, tools, *_ = make_graph(
        {"RouteDecision": [RESEARCH], "Grade": [REJECT, REJECT]},
        [tool_calls("q1"), "Done.", "Draft one.", tool_calls("q2"), "Done.", "Draft two."],
    )
    events = parse_sse((await post_chat(make_app(graph, tools), "Frage?")).text)

    # Only one retry: after the second rejection the turn ends (with the last draft).
    assert names(events).count("retry") == 1
    assert names(events)[-2:] == ["sources", "done"]
    assert events[-1][1]["grounded"] is False


async def test_direct_path_streams_answer_without_sources():
    graph, tools, model, _ = make_graph(
        {"RouteDecision": [DIRECT]}, ["Hallo! Wie kann ich helfen?"]
    )
    events = parse_sse((await post_chat(make_app(graph, tools), "Hallo", "t-direct")).text)

    assert names(events) == ["status", "status", *["token"] * 5, "done"]
    assert statuses(events) == [
        ("router", "Analysiere Frage …"),
        ("answer", "Formuliere Antwort …"),
    ]
    assert tokens(events) == "Hallo! Wie kann ich helfen?"
    assert events[-1] == ("done", {"thread_id": "t-direct", "grounded": True})


async def test_server_creates_thread_id_when_missing():
    graph, tools, *_ = make_graph({"RouteDecision": [DIRECT]}, ["Hi."])
    events = parse_sse((await post_chat(make_app(graph, tools), "Hallo")).text)

    thread_id = events[-1][1]["thread_id"]
    assert str(uuid.UUID(thread_id)) == thread_id


async def test_follow_up_in_same_thread_sees_history():
    graph, tools, model, _ = make_graph(
        {"RouteDecision": [DIRECT, DIRECT]}, ["Erste Antwort.", "Zweite Antwort."]
    )
    app = make_app(graph, tools)
    async with client_for(app) as client:
        for text in ("Erste Frage", "Und weiter?"):
            response = await client.post(
                "/api/chat", json={"thread_id": "t-follow", "message": text}, headers=AUTH
            )
            assert parse_sse(response.text)[-1][0] == "done"

    second_call = model.calls[-1]
    assert [m.content for m in second_call if isinstance(m, HumanMessage | AIMessage)] == [
        "Erste Frage",
        "Erste Antwort.",
        "Und weiter?",
    ]


async def test_graph_exception_becomes_error_event_and_releases_thread():
    # No scripted route: the router raises inside the graph.
    graph, tools, *_ = make_graph({}, [])
    app = make_app(graph, tools)
    async with client_for(app) as client:
        response = await client.post(
            "/api/chat", json={"thread_id": "t-err", "message": "Frage"}, headers=AUTH
        )
        assert app.state.services.active_threads == set()

    events = parse_sse(response.text)
    assert names(events) == ["status", "error"]
    assert "AssertionError" in events[-1][1]["message"]


async def test_busy_thread_gets_error_event():
    graph, tools, *_ = make_graph({}, [])
    app = make_app(graph, tools)
    async with client_for(app) as client:
        app.state.services.active_threads.add("t-busy")
        response = await client.post(
            "/api/chat", json={"thread_id": "t-busy", "message": "Frage"}, headers=AUTH
        )
    assert parse_sse(response.text) == [("error", {"message": BUSY_MESSAGE})]


# --- validation and auth ------------------------------------------------------------------------


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"message": ""},
        {"message": "   \n "},
        {"message": "x" * 8_001},
        {"message": "Hallo", "thread_id": "has spaces"},
        {"message": "Hallo", "thread_id": "a/b"},
        {"message": "Hallo", "thread_id": "x" * 129},
    ],
)
async def test_invalid_chat_bodies_are_rejected(body):
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools)) as client:
        response = await client.post("/api/chat", json=body, headers=AUTH)
    assert response.status_code == 422


@pytest.mark.parametrize("headers", [{}, {"X-API-Key": "wrong"}, {"X-API-Key": "tëst".encode()}])
async def test_chat_requires_api_key(headers):
    graph, tools, *_ = make_graph({}, [])
    async with client_for(make_app(graph, tools)) as client:
        response = await client.post("/api/chat", json={"message": "Hallo"}, headers=headers)
    assert response.status_code == 401
    assert "API-Key" in response.json()["detail"]


# --- units --------------------------------------------------------------------------------------


def test_format_sse_is_one_event_with_single_line_json():
    text = format_sse("token", {"text": "Zeile 1\nZeile 2 – ä"})
    assert text == 'event: token\ndata: {"text":"Zeile 1\\nZeile 2 – ä"}\n\n'


def test_retry_reason_only_for_rejection_without_final_message():
    assert retry_reason({"grade": REJECT}) is not None
    assert retry_reason({"grade": OK}) is None
    assert retry_reason({"grade": REJECT, "grounded": False, "messages": ["final"]}) is None
    assert retry_reason(None) is None
    no_claims = Grade(grounded=False, unsupported_claims=[], suggested_query=None)
    assert (
        retry_reason({"grade": no_claims}) == "Nicht alle Aussagen sind durch die Dokumente belegt."
    )


async def test_keepalive_comments_while_source_is_silent():
    async def slow():
        await asyncio.sleep(0.05)
        yield "event: done\ndata: {}\n\n"

    async def connected() -> bool:
        return False

    items = [
        item
        async for item in stream_until_disconnect(
            slow(), connected, poll_seconds=0.01, keepalive_seconds=0.02
        )
    ]
    assert KEEPALIVE in items
    assert items[-1] == "event: done\ndata: {}\n\n"


async def test_disconnect_cancels_the_graph_run():
    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def blocking_reply(messages):
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    class BlockingModel(ScriptedChatModel):
        async def _agenerate(self, messages, stop=None, run_manager=None, **kwargs):
            await blocking_reply(messages)

    fast = ScriptedChatModel(structured={"RouteDecision": [DIRECT]})
    graph = build_graph(
        BlockingModel(), fast, [FakeSearch().as_tool()], InMemorySaver(serde=checkpoint_serde())
    )

    async def disconnected() -> bool:
        return started.is_set()

    items = [
        item
        async for item in stream_until_disconnect(
            graph_events(graph, "Hallo", "t-gone"), disconnected, poll_seconds=0.01
        )
    ]
    assert all("event: done" not in item for item in items)
    await asyncio.wait_for(cancelled.wait(), 1)


async def test_load_tools_retries_until_mcp_is_up():
    attempts = []
    sleeps = []

    async def load():
        attempts.append(1)
        if len(attempts) < 3:
            raise ConnectionError("refused")
        return [FakeSearch().as_tool()]

    async def sleep(seconds):
        sleeps.append(seconds)

    tools = await load_tools_with_retry(load, "http://mcp", wait_seconds=60, sleep=sleep)
    assert [tool.name for tool in tools] == ["search_documents"]
    assert sleeps == [1.0, 2.0]


async def test_load_tools_gives_up_after_wait_time():
    async def load():
        raise ConnectionError("refused")

    async def sleep(seconds):
        pass

    with pytest.raises(RuntimeError, match="not reachable"):
        await load_tools_with_retry(load, "http://mcp", wait_seconds=0, sleep=sleep)


async def test_sources_follow_evidence_numbering():
    search = FakeSearch({"q": [hit("a", 0.5, page=1), hit("b", 0.9, page=2)]})
    graph, tools, *_ = make_graph(
        {"RouteDecision": [RESEARCH], "Grade": [OK]},
        [tool_calls("q"), "ok", "A [1] B [2]."],
        search,
    )
    events = parse_sse((await post_chat(make_app(graph, tools), "Frage")).text)
    sources = dict(events)["sources"]
    # Evidence is sorted by score, and so are the [n] numbers of the answer prompt.
    assert [(s["n"], s["page"]) for s in sources] == [(1, 2), (2, 1)]


# --- rollback of failed / cancelled turns -------------------------------------------------------


def fail(messages):
    raise RuntimeError("model down")


async def history(app, thread_id: str):
    """(status code, [(role, content)]) of `GET /api/threads/{thread_id}`."""
    async with client_for(app) as client:
        response = await client.get(f"/api/threads/{thread_id}", headers=AUTH)
    if response.status_code != 200:
        return response.status_code, []
    return 200, [(m["role"], m["content"]) for m in response.json()["messages"]]


def conversation(call) -> list[str]:
    return [m.content for m in call if isinstance(m, HumanMessage | AIMessage)]


async def test_failed_turn_leaves_no_dangling_question():
    graph, tools, model, _ = make_graph(
        {"RouteDecision": [DIRECT, RESEARCH, DIRECT], "Grade": []},
        # turn 1 ok; turn 2 fails in the answer node after research; turn 3 ok
        ["Antwort 1.", tool_calls("q"), "Done.", fail, "Antwort 3."],
    )
    app = make_app(graph, tools)
    async with client_for(app) as client:
        for text in ("Frage 1", "Frage 2"):
            response = await client.post(
                "/api/chat", json={"thread_id": "t-fail", "message": text}, headers=AUTH
            )
    assert names(parse_sse(response.text))[-1] == "error"
    assert await history(app, "t-fail") == (200, [("user", "Frage 1"), ("assistant", "Antwort 1.")])
    assert (await graph.aget_state({"configurable": {"thread_id": "t-fail"}})).next == ()

    async with client_for(app) as client:
        response = await client.post(
            "/api/chat", json={"thread_id": "t-fail", "message": "Frage 3"}, headers=AUTH
        )
    assert parse_sse(response.text)[-1][0] == "done"
    # The model never sees the failed question: no two user messages in a row.
    assert conversation(model.calls[-1]) == ["Frage 1", "Antwort 1.", "Frage 3"]
    assert await history(app, "t-fail") == (
        200,
        [
            ("user", "Frage 1"),
            ("assistant", "Antwort 1."),
            ("user", "Frage 3"),
            ("assistant", "Antwort 3."),
        ],
    )


async def test_failed_first_turn_leaves_no_thread():
    graph, tools, *_ = make_graph({}, [])  # the router raises
    app = make_app(graph, tools)
    events = parse_sse((await post_chat(app, "Frage", "t-new")).text)
    assert names(events)[-1] == "error"
    assert await history(app, "t-new") == (404, [])


def blocking_model(responses, block_on_call: int, started: asyncio.Event):
    """Streaming fake model whose `block_on_call`-th call (1-based) hangs until cancelled."""
    count = [0]

    class Model(StreamingScriptedChatModel):
        async def _astream(self, messages, stop=None, run_manager=None, **kwargs):
            count[0] += 1
            if count[0] == block_on_call:
                started.set()
                await asyncio.Event().wait()
            async for chunk in super()._astream(messages, stop, run_manager, **kwargs):
                yield chunk

    return Model(responses=responses)


async def run_turn(graph, message, thread_id, disconnected=None):
    async def connected() -> bool:
        return False

    return [
        item
        async for item in stream_until_disconnect(
            graph_events(graph, message, thread_id), disconnected or connected, poll_seconds=0.01
        )
    ]


async def test_disconnect_leaves_no_dangling_question():
    started = asyncio.Event()
    model = blocking_model(["Antwort 1.", "Antwort 3."], block_on_call=2, started=started)
    fast = ScriptedChatModel(structured={"RouteDecision": [DIRECT, DIRECT, DIRECT]})
    graph = build_graph(model, fast, [], InMemorySaver(serde=checkpoint_serde()))

    async def disconnected() -> bool:
        return started.is_set()

    assert "event: done" in (await run_turn(graph, "Frage 1", "t-gone"))[-1]
    items = await run_turn(graph, "Frage 2", "t-gone", disconnected)
    assert all("event: done" not in item for item in items)

    app = make_app(graph)
    assert await history(app, "t-gone") == (200, [("user", "Frage 1"), ("assistant", "Antwort 1.")])

    assert "event: done" in (await run_turn(graph, "Frage 3", "t-gone"))[-1]
    assert conversation(model.calls[-1]) == ["Frage 1", "Antwort 1.", "Frage 3"]
    assert [role for role, _ in (await history(app, "t-gone"))[1]] == ["user", "assistant"] * 2


async def test_cancelled_consumer_rolls_back_turn():
    # Starlette-style: the task that iterates the events is cancelled directly.
    started = asyncio.Event()
    model = blocking_model([], block_on_call=1, started=started)
    fast = ScriptedChatModel(structured={"RouteDecision": [DIRECT]})
    graph = build_graph(model, fast, [], InMemorySaver(serde=checkpoint_serde()))

    async def consume():
        async for _ in graph_events(graph, "Frage", "t-cancel"):
            pass

    task = asyncio.create_task(consume())
    await asyncio.wait_for(started.wait(), 1)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    snapshot = await graph.aget_state({"configurable": {"thread_id": "t-cancel"}})
    assert snapshot.values.get("messages") == []


async def test_rollback_survives_cancellation_of_the_caller():
    graph, *_ = make_graph({"RouteDecision": []}, [])
    config = {"configurable": {"thread_id": "t-shield"}}
    with pytest.raises(AssertionError):  # router: nothing scripted
        await graph.ainvoke({"messages": [HumanMessage("Frage", id="q-1")]}, config)

    gate = asyncio.Event()
    original = graph.abulk_update_state

    async def slow_update(*args, **kwargs):
        await gate.wait()
        return await original(*args, **kwargs)

    graph.abulk_update_state = slow_update
    caller = asyncio.create_task(_rollback_turn(graph, config, "q-1"))
    await asyncio.sleep(0.01)
    caller.cancel()
    with pytest.raises(asyncio.CancelledError):
        await caller
    gate.set()
    for _ in range(100):
        if not (await graph.aget_state(config)).values.get("messages"):
            break
        await asyncio.sleep(0.01)
    assert (await graph.aget_state(config)).values.get("messages") == []


async def test_completed_turn_is_not_rolled_back():
    graph, tools, *_ = make_graph({"RouteDecision": [DIRECT]}, ["Hallo!"])
    app = make_app(graph, tools)
    assert parse_sse((await post_chat(app, "Hallo", "t-ok")).text)[-1][0] == "done"
    config = {"configurable": {"thread_id": "t-ok"}}
    question = (await graph.aget_state(config)).values["messages"][0]

    # E.g. cancelled after the final answer was stored: the turn stays as it is.
    assert await discard_unanswered_turn(graph, config, question.id) is False
    assert await history(app, "t-ok") == (200, [("user", "Hallo"), ("assistant", "Hallo!")])


async def test_rollback_failure_is_logged_not_raised(caplog):
    graph, tools, *_ = make_graph({}, [])  # the router raises

    async def broken(*args, **kwargs):
        raise RuntimeError("checkpointer down")

    graph.abulk_update_state = broken
    events = parse_sse((await post_chat(make_app(graph, tools), "Frage", "t-broken")).text)
    assert names(events) == ["status", "error"]
    assert "AssertionError" in events[-1][1]["message"]
    assert "could not remove the unanswered question" in caplog.text
