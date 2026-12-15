"""Mock of the API (SPEC §7) for trying the chat UI before the real backend exists.

Usage::

    uv run python scripts/mock_sse_server.py [--port 8000]

Then open http://127.0.0.1:8000/ and enter the API key ``dev``.

Serves ``src/assistant/api/static/index.html`` at ``/`` and fake ``/api/*`` endpoints with canned
data (fictional companies, no real figures). Not part of the product; for UI development only.

``POST /api/chat`` behaviour, chosen by the message text:

- contains "fehler" / "error"  -> status, then an ``error`` event
- contains "hallo" / "danke"   -> direct route: tokens + ``done`` without sources
- anything else                -> research route: status events, a first draft via tokens,
  ``retry``, a second draft with ``[1]``/``[2]`` citations, ``sources``, ``done``.
  ``grounded`` alternates between true and false across research requests.

To exercise the client's SSE parser the stream is deliberately awkward: every other response
uses CRLF line endings, it contains comment (keep-alive) lines, the ``sources`` JSON is split
over several ``data:`` lines, and the bytes are sent in random small pieces that split events,
lines and multi-byte UTF-8 characters. One source excerpt contains HTML to check that the UI
renders it as text.
"""

from __future__ import annotations

import argparse
import asyncio
import itertools
import json
import random
import re
import uuid
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

import uvicorn
from fastapi import Depends, FastAPI, Header, HTTPException
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

API_KEY = "dev"
INDEX_HTML = (
    Path(__file__).resolve().parent.parent / "src" / "assistant" / "api" / "static" / "index.html"
)

DOCUMENTS = [
    {
        "source": "MUSTERCORP_2022_10K.pdf",
        "pages": 112,
        "chunks": 431,
        "indexed_at": "2026-12-15T09:12:00+00:00",
    },
    {
        "source": "BEISPIEL_INC_2023_10K.pdf",
        "pages": 98,
        "chunks": 377,
        "indexed_at": "2026-12-15T09:14:30+00:00",
    },
    {
        "source": "quartal/DEMO_HOLDINGS_2023Q2_10Q.pdf",
        "pages": 1,
        "chunks": 1,
        "indexed_at": "2026-12-15T09:15:05+00:00",
    },
]

DRAFT_1 = (
    "Der Umsatz der Mustercorp lag im Geschäftsjahr 2022 bei rund 12,4 Mrd. € [1]. "
    "Das entspricht einem Wachstum von etwa 15 % gegenüber dem Vorjahr."
)

DRAFT_2 = (
    "**Kurzfassung:** Die Mustercorp meldet für 2022 einen Umsatz von 12,4 Mrd. € [1].\n\n"
    "Wichtige Punkte:\n"
    "- Der Umsatz stieg gegenüber 2021 um 8,1 % [2].\n"
    "- Das operative Ergebnis betrug 1,9 Mrd. € – vor allem getragen vom Segment „Industrie“ [1].\n"
    "- Währungseffekte wirkten sich mit –1,2 % aus [2].\n\n"
    "Alle Angaben stammen aus dem Jahresbericht (10-K) 2022 [1][2]."
)

SOURCES = [
    {
        "n": 1,
        "source": "MUSTERCORP_2022_10K.pdf",
        "page": 34,
        "text": (
            "Net sales for fiscal 2022 were €12.4 billion. Operating income amounted to "
            "€1.9 billion, driven primarily by the Industrial segment, which accounted for 58% "
            "of total operating income. Management believes that the diversified portfolio "
            "positions the company well for the coming years. The following table summarizes "
            "results by segment for the years ended December 31, 2022 and 2021 (in millions).\n"
            "Industrial    7,210    6,640\n"
            "Consumer      3,105    2,998\n"
            "Health        2,085    1,830"
        ),
    },
    {
        "n": 2,
        "source": "MUSTERCORP_2022_10K.pdf",
        "page": 36,
        "text": (
            "Sales increased 8.1% compared with 2021; currency translation reduced sales by 1.2%. "
            "<img src=x onerror=\"alert('XSS')\"> <b>This HTML must appear as plain text.</b>"
        ),
    },
]

DIRECT_ANSWER = (
    "Hallo! Ich beantworte Fragen zu den indexierten Geschäftsberichten. "
    "Fragen Sie zum Beispiel: „Wie hoch war der Umsatz der Mustercorp 2022?“"
)

app = FastAPI(title="Mock-API für die Chat-UI")
threads: dict[str, list[dict[str, Any]]] = {}
_grounded_toggle = itertools.cycle([True, False])
_crlf_toggle = itertools.cycle([False, True])


class ChatRequest(BaseModel):
    thread_id: str | None = None
    message: str = Field(min_length=1)


def require_key(x_api_key: str | None = Header(default=None)) -> None:
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Ungültiger oder fehlender API-Key")


def sse(event: str, data: Any, *, multiline: bool = False) -> str:
    """Format one SSE event (LF line endings; converted to CRLF later if requested)."""
    payload = json.dumps(data, ensure_ascii=False, indent=2 if multiline else None)
    lines = "".join(f"data: {line}\n" for line in payload.split("\n"))
    return f"event: {event}\n{lines}\n"


def tokens(text: str) -> list[str]:
    return re.findall(r"\S+\s*|\s+", text)


async def script(req: ChatRequest, thread_id: str) -> AsyncIterator[tuple[str, float]]:
    """Yield (sse_text, delay_before) pairs describing the fake graph run."""
    msg = req.message.lower()
    history = threads.setdefault(thread_id, [])
    history.append({"role": "user", "content": req.message})

    yield ": mock stream start\n\n", 0.0
    yield sse("status", {"node": "router", "message": "Analysiere Frage …"}), 0.2

    if "fehler" in msg or "error" in msg:
        yield sse("status", {"node": "research", "message": "Durchsuche Dokumente …"}), 0.5
        yield sse("error", {"message": "MCP-Server nicht erreichbar (simulierter Fehler)."}), 0.6
        return

    if "hallo" in msg or "danke" in msg:
        yield sse("status", {"node": "answer", "message": "Formuliere Antwort …"}), 0.4
        for t in tokens(DIRECT_ANSWER):
            yield sse("token", {"text": t}), 0.03
        history.append({"role": "assistant", "content": DIRECT_ANSWER, "grounded": True})
        yield sse("done", {"thread_id": thread_id, "grounded": True}), 0.1
        return

    grounded = next(_grounded_toggle)
    yield sse("status", {"node": "research", "message": "Durchsuche Dokumente …"}), 0.5
    yield ": keep-alive\n\n", 0.4
    yield sse("status", {"node": "answer", "message": "Formuliere Antwort …"}), 0.5
    for t in tokens(DRAFT_1):
        yield sse("token", {"text": t}), 0.03
    yield sse("status", {"node": "grader", "message": "Prüfe Antwort …"}), 0.3
    yield sse("retry", {"reason": "Das Wachstum von 15 % ist durch die Belege nicht gedeckt."}), 0.8
    yield sse("status", {"node": "research", "message": "Suche weitere Belege …"}), 0.2
    yield sse("status", {"node": "answer", "message": "Formuliere Antwort …"}), 0.6
    for t in tokens(DRAFT_2):
        yield sse("token", {"text": t}), 0.03
    yield sse("status", {"node": "grader", "message": "Prüfe Antwort …"}), 0.3
    yield sse("sources", SOURCES, multiline=True), 0.7
    history.append(
        {"role": "assistant", "content": DRAFT_2, "sources": SOURCES, "grounded": grounded}
    )
    yield sse("done", {"thread_id": thread_id, "grounded": grounded}), 0.1


async def chop(req: ChatRequest, thread_id: str) -> AsyncIterator[bytes]:
    """Send the script's bytes in random small pieces, carrying a tail over to the next event."""
    crlf = next(_crlf_toggle)
    rng = random.Random()
    carry = b""
    async for text, delay in script(req, thread_id):
        if delay:
            await asyncio.sleep(delay)
        if crlf:
            text = text.replace("\n", "\r\n")
        carry += text.encode("utf-8")
        # Keep a random tail (possibly mid-line or mid-character) for the next write.
        keep = rng.randint(0, min(6, len(carry)))
        while len(carry) > keep:
            size = min(rng.randint(1, 24), len(carry) - keep)
            yield carry[:size]
            carry = carry[size:]
    if carry:
        yield carry


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(INDEX_HTML, headers={"Cache-Control": "no-store"})


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok", "qdrant": "mock", "mcp": "mock"}


@app.post("/api/chat", dependencies=[Depends(require_key)])
async def chat(req: ChatRequest) -> StreamingResponse:
    thread_id = req.thread_id or str(uuid.uuid4())
    return StreamingResponse(
        chop(req, thread_id),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/threads/{thread_id}", dependencies=[Depends(require_key)])
async def get_thread(thread_id: str) -> dict[str, Any]:
    if thread_id not in threads:
        raise HTTPException(status_code=404, detail="Gespräch nicht gefunden")
    return {"thread_id": thread_id, "messages": threads[thread_id]}


@app.get("/api/documents", dependencies=[Depends(require_key)])
async def documents() -> list[dict[str, Any]]:
    return DOCUMENTS


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    print(f"Mock-API läuft: http://{args.host}:{args.port}/  (API-Key: {API_KEY})")
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
