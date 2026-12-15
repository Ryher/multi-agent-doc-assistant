# PLAN – Umsetzung

Grundlage: [SPEC.md](SPEC.md). Jede Phase endet mit etwas Lauffähigem und grünen Tests.
Haken setzen, sobald ein Schritt erledigt **und** geprüft ist.

## Zielstruktur

```
.
├── pyproject.toml / uv.lock
├── Dockerfile
├── docker-compose.yml
├── .env.example
├── data/docs/                  # PDFs (Bind-Mount, NICHT eingecheckt – Lizenz CC BY-NC)
├── scripts/fetch_financebench.py
├── src/assistant/
│   ├── config.py               # Settings (pydantic-settings)
│   ├── llm.py                  # Claude-Modelle (Haupt + schnell)
│   ├── embeddings.py           # fastembed-Wrapper (bge-base-en-v1.5), austauschbar für Tests
│   ├── logging.py
│   ├── rag/
│   │   ├── pdf.py              # Text pro Seite
│   │   ├── chunking.py
│   │   └── store.py            # Qdrant: ensure_collection, upsert, delete, search, list
│   ├── ingest/
│   │   ├── pipeline.py         # index_file, remove_file, reconcile
│   │   ├── watcher.py          # PollingObserver + Entprellen
│   │   └── __main__.py         # --once / Dauerbetrieb
│   ├── mcp_server/
│   │   ├── server.py           # FastMCP: search_documents, list_documents
│   │   └── __main__.py
│   ├── graph/
│   │   ├── state.py
│   │   ├── prompts.py
│   │   ├── nodes/{router,research,answer,grader}.py
│   │   └── builder.py          # build_graph(llm, fast_llm, tools, checkpointer)
│   └── api/
│       ├── main.py             # App, Lifespan (MCP-Client, Checkpointer, Graph)
│       ├── routes.py
│       ├── sse.py              # Graph-Events → SSE-Events
│       ├── auth.py
│       └── static/index.html
├── tests/
└── eval/
    ├── extra_questions.yaml    # 3 unbeantwortbare Fragen (FinanceBench-Fragen kommen per Skript)
    ├── data.py / metrics.py / judge.py / usage.py
    ├── run.py
    └── results/
```

---

## Phase 0 – Gerüst

- [x] `git init`, `.gitignore` (inkl. `.env`, `data/state/`, `data/docs/*.pdf`, `eval/results/`,
      `eval/financebench_questions.jsonl`)
- [x] `uv init` mit `src/`-Layout, Python 3.12; Abhängigkeiten anlegen
- [x] `ruff`-Konfiguration in `pyproject.toml`, `pytest`-Konfiguration
- [x] `config.py` mit allen Variablen aus SPEC §8, `.env.example`
- [x] `llm.py`: Fabrikfunktionen für Haupt- und schnelles Claude-Modell (keine Aufrufe beim Import)
- [x] `embeddings.py`: kleines Protokoll `Embedder` (`embed_documents`, `embed_query`, `dimensions`)
      plus fastembed-Implementierung (Modell wird erst bei Benutzung geladen) und `FakeEmbedder` für Tests

**Fertig wenn:** `uv run pytest` (ein Smoke-Test für Settings) und `uv run ruff check` grün.

## Phase 1 – RAG-Kern

- [x] `scripts/fetch_financebench.py`: lädt das Open Sample (Fragen-JSONL + Dokument-Metadaten),
      wählt die N Berichte mit den meisten Fragen (Standard 12), lädt deren PDFs nach `data/docs/`,
      schreibt die zugehörigen Fragen nach `eval/financebench_questions.jsonl`; idempotent
- [x] Seitennummerierung des Datensatzes (0- oder 1-basiert) an 2–3 Fragen gegen `pypdf` prüfen
      und im Skript dokumentieren
- [x] `rag/pdf.py`: Seiten-Texte mit Seitennummer; leere/kaputte PDFs → klarer Fehler
- [x] `rag/chunking.py`: Chunks pro Seite, 1000/150, Werte aus Config
- [x] `rag/store.py`: Collection anlegen (idempotent, Payload-Index `source`), Upsert mit
      deterministischen IDs, Löschen nach `source`, Suche mit optionalem Filter, Dokumentliste
- [x] Tests mit In-Memory-Qdrant, Fake-Embeddings und per `fpdf2` erzeugten Test-PDFs

**Fertig wenn:** Test indexiert eine Test-PDF, findet einen bekannten Satz mit korrekter
Seite, erneutes Indexieren erzeugt keine Duplikate, Löschen entfernt alle Chunks. Manuell: ein
FinanceBench-Bericht mit echtem `bge-base` indexiert, Suche nach einer Eval-Frage trifft die Belegseite.

## Phase 2 – Ingestor

- [x] `ingest/pipeline.py`: `index_file` (Hash vergleichen, ggf. alte Chunks löschen),
      `remove_file`, `reconcile(docs_dir)` (Platte vs. Index)
- [x] `ingest/watcher.py`: PollingObserver, Entprellen über stabile Dateigröße,
      Umbenennen = löschen + neu, Fehler pro Datei loggen und weitermachen
- [x] `python -m assistant.ingest [--once]`
- [x] Tests: Reconcile-Fälle (neu/geändert/gelöscht), Entprellen, kaputtes PDF stoppt nichts
- [x] Manuell gegen Qdrant (Windows-Binary statt Docker): hinzufügen, löschen, verschieben

**Fertig wenn:** Gegen ein lokales Qdrant (`docker run qdrant/qdrant`) und echte Embeddings
landet eine hineinkopierte PDF im Index (manuell geprüft; bei 10-K-Berichten mit 100+ Seiten
die tatsächliche Indexierdauer auf CPU messen und notieren).

## Phase 3 – MCP-Server

- [x] `mcp_server/server.py`: FastMCP, Streamable HTTP auf Port 8001, Tools laut SPEC §6
- [x] Gute Tool-Beschreibungen und Parametervalidierung (`top_k` 1–20)
- [x] Tests über In-Process-MCP-Client
- [x] Manuell: Verbindung über HTTP mit einem MCP-Client (Python-SDK; der MCP Inspector bräuchte
      Node.js, das hier nicht installiert ist)

**Fertig wenn:** Ein externer MCP-Client listet beide Tools und `search_documents` liefert Treffer mit Seite.

## Phase 4 – Agenten-Graph

- [x] `graph/state.py` mit `Evidence`, `Grade`, `AgentState`
- [x] `graph/prompts.py`: alle Prompts zentral
- [x] Knoten `router`, `research` (Tool-Loop, max. 3 Aufrufe, Evidence deduplizieren),
      `answer` (Belege `[n]`, „nicht gefunden"-Fall), `grader`
- [x] `builder.py`: Kanten und Bedingungen laut SPEC §4.1, Reset der Turn-Felder,
      Tools werden injiziert (Tests ohne MCP möglich)
- [x] Tests mit Fake-Modellen und Fake-Tool: direct-Pfad, research-Pfad, Prüfer lehnt ab →
      zweite Runde, Prüfer lehnt zweimal ab → Ende mit `grounded=false`, leere Evidence
- [x] Kleines Skript `scripts/ask.py "Frage"` zum manuellen Testen gegen echte Dienste
- [x] Manueller Test mit `ask.py` gegen echtes Claude + MCP (Ulta-Bericht; EN-Frage + DE-Folgefrage)

**Fertig wenn:** Tests grün; `scripts/ask.py` beantwortet eine FinanceBench-Frage (einmal auf
Englisch, einmal auf Deutsch) mit korrekten Belegen.

## Phase 5 – API

- [x] `api/main.py`: Lifespan baut MCP-Client (`langchain-mcp-adapters`), `AsyncSqliteSaver`
      und Graph einmalig auf
- [x] `api/sse.py`: `graph.astream_events` → SSE-Events laut SPEC §7.2 (inkl. `retry`)
- [x] Routen `/api/chat`, `/api/threads/{id}`, `/api/documents`, `/health`
- [x] `api/auth.py`: `X-API-Key`-Abhängigkeit für `/api/*`
- [x] Tests mit `httpx.AsyncClient` und Fake-Graph: SSE-Reihenfolge, 401 ohne Key, Thread-Verlauf
- [x] Manuell: `curl -N`, deutsche Folgefrage, Verlauf nach API-Neustart, echte UI im Browser
- [x] Abgebrochener Turn (Client trennt) hinterlässt die Frage ohne Antwort im Verlauf → in Phase 9 behoben

**Fertig wenn:** `curl -N` auf `/api/chat` zeigt den Event-Stream; Folgefrage im selben
Thread nutzt den Kontext.

## Phase 6 – Chat-UI

- [x] `static/index.html`: Verlauf, Statuszeile, Token-Streaming, `retry` ersetzt Text,
      aufklappbare Quellen, Hinweis bei `grounded=false`, „Neues Gespräch", Dokumentliste,
      API-Key-Abfrage mit `localStorage`
- [x] SSE per `fetch` + `ReadableStream` (weil POST mit Header; `EventSource` kann das nicht)
- [x] `scripts/mock_sse_server.py`: Mock-API zum Ausprobieren der UI ohne echtes Backend

**Fertig wenn:** Im Browser lässt sich ein komplettes Gespräch mit Quellen führen.

## Phase 7 – Docker

- [x] `Dockerfile`: Multi-Stage mit `uv`, schlankes Runtime-Image, Non-Root-User
- [x] `docker-compose.yml`: vier Services laut SPEC §3, Healthchecks, `depends_on` mit
      `condition: service_healthy`, Volumes `qdrant_data`, `api_data`, `models_cache`, Bind-Mount `./data/docs`
- [x] Nur Port 8000 nach außen; 8001 nur an `127.0.0.1` (Eval, lokale MCP-Clients)
- [x] Im echten Stack geprüft: Kriterien 1, 2, 5, 9 (Kriterium 3/4/8 → Eval)

**Fertig wenn:** Frischer Klon + `.env` + `docker compose up` erfüllt Akzeptanzkriterien 1–5
aus SPEC §10.

## Phase 8 – Eval

- [x] `eval/extra_questions.yaml` mit 3 unbeantwortbaren Fragen
- [x] `eval/run.py`: FinanceBench-Fragen + Zusatzfragen durch den Graphen, Metriken laut
      SPEC §9.2 (inkl. LLM-Richter), `--limit N`, Tabelle + JSON
- [x] Ersten Lauf auswerten; bei Trefferquote < 0,7 Chunking/`top_k`/Prompts anpassen
      (Trefferquote 0,846 → keine Anpassung nötig; Prompt-Ideen für die Antwortqualität als v2 notiert,
      zweiter Lauf aus Budgetgründen nicht gemacht)

**Fertig wenn:** Retrieval-Trefferquote@5 ≥ 0,7, Ergebnis-JSON abgelegt.

## Phase 9 – Abschluss

- [x] `README.md`: Was es ist, Architekturdiagramm, Schnellstart, Eval-Ergebnis, Designentscheidungen
- [x] Alle Akzeptanzkriterien aus SPEC §10 einmal komplett durchgehen (Ergebnis in FORTSCHRITT.md)
- [x] Offene Ideen für v2 notieren (Hybrid-Suche, Reranking, Tabellenextraktion, Tracing, Azure OpenAI als Anbieter)
- [x] Offener Punkt aus Phase 5 behoben: abgebrochene/fehlgeschlagene Turns hinterlassen keine Frage ohne Antwort
