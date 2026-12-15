# SPEC – Multi-Agent-Dokumentenassistent

> Status: Entwurf v2 · 2026-12-15 (Claude statt Azure, lokale BGE-Embeddings, FinanceBench)

## 1. Ziel

Ein Assistent beantwortet Fragen zu Firmendokumenten (PDF) mit Quellenangaben.
Als Dokumente dienen echte Geschäftsberichte (10-K) aus dem öffentlichen Datensatz
**FinanceBench**, der passende Fragen mit Referenzantworten und Belegseiten mitbringt.
Mehrere Agenten arbeiten in einem LangGraph-Graphen zusammen: Ein Router entscheidet,
ob recherchiert werden muss, ein Recherche-Agent durchsucht die Dokumente über ein MCP-Tool,
ein Antwort-Agent formuliert die Antwort, ein Prüfer checkt, ob jede Aussage belegt ist.

Das Projekt ist ein **Portfolio- und Lernprojekt**: sauber gebaut, getestet, lokal per
`docker compose up` lauffähig, mit klarer Architektur zum Vorzeigen.

### Nicht-Ziele (v1)

- Benutzerkonten, Mandanten, Rechte pro Dokument (nur ein gemeinsamer API-Key)
- Andere Formate als PDF, OCR für gescannte PDFs
- Websuche oder weitere Tools außer der Dokumentensuche
- Deployment in die Cloud, CI/CD, Monitoring-Stack
- Azure OpenAI oder andere LLM-Anbieter als Claude (Kandidat für v2, per Config umschaltbar)
- Hybrid-Suche (BM25 + Vektor) und Reranking (Kandidat für v2)
- Gute Tabellenextraktion aus PDFs (bekannte Schwäche, siehe §9.3)

## 2. Tech-Stack

| Bereich | Wahl |
|---|---|
| Sprache | Python 3.12, Paketverwaltung mit `uv` |
| Orchestrierung | LangGraph |
| LLM | Anthropic Claude über `langchain-anthropic` (Modell-IDs per ENV, siehe §4.4) |
| Embeddings | `BAAI/bge-base-en-v1.5` (768 Dim.), lokal auf der CPU über `fastembed` (ONNX, kein PyTorch) |
| Vektordatenbank | Qdrant (eigener Container) |
| Tools | MCP-Server mit dem offiziellen `mcp`-SDK (FastMCP), Transport *Streamable HTTP* |
| MCP-Client | `langchain-mcp-adapters` |
| API | FastAPI, Streaming per Server-Sent Events (SSE) |
| Gedächtnis | LangGraph SQLite-Checkpointer (`langgraph-checkpoint-sqlite`) |
| PDF | `pypdf` (MIT-Lizenz; bewusst nicht PyMuPDF wegen AGPL) |
| Dateiüberwachung | `watchdog` mit **PollingObserver** (siehe 5.1) |
| Konfiguration | `pydantic-settings`, alles über Umgebungsvariablen / `.env` |
| Qualität | `pytest`, `ruff` (Lint + Format) |
| Auslieferung | Docker, `docker-compose.yml` |

## 3. Architektur

```
                    ┌──────────────────────────────────────────┐
 Browser ──HTTP──▶  │ api  (FastAPI + Chat-UI + LangGraph)     │
                    │   router → research → answer → grader    │
                    └───────────────┬──────────────────────────┘
                                    │ MCP (Streamable HTTP)
                    ┌───────────────▼──────────────┐
                    │ mcp-docs  (MCP-Server)       │
                    │   search_documents           │
                    │   list_documents             │
                    └───────────────┬──────────────┘
                                    │
 ./data/docs ──▶ ┌──────────────┐   │   ┌─────────────────┐
  (PDFs)         │ ingestor     │───┴──▶│ qdrant          │
                 │ (Watcher)    │       │ collection docs │
                 └──────────────┘       └─────────────────┘
```

Vier Container, **ein gemeinsames Image** (unterschiedlicher Startbefehl) plus das offizielle Qdrant-Image:

| Service | Aufgabe | Port |
|---|---|---|
| `qdrant` | Vektorspeicher, Volume `qdrant_data` | 6333 (intern) |
| `mcp-docs` | MCP-Server mit Suchtools, bettet Suchanfragen ein | 8001 (intern) |
| `ingestor` | Überwacht `./data/docs`, indexiert PDFs | – |

`mcp-docs` und `ingestor` laden dasselbe Embedding-Modell. Es wird beim ersten Start einmal
heruntergeladen (~200 MB) und im gemeinsamen Volume `models_cache` zwischengespeichert.
| `api` | FastAPI, Graph, Chat-UI, Volume `api_data` (SQLite) | 8000 (nach außen) |

Der Graph greift **nur über MCP** auf die Dokumente zu, nie direkt auf Qdrant. So bleibt das
Tool austauschbar und auch von anderen MCP-Clients (z. B. Claude Desktop) nutzbar.

## 4. Agenten-Graph

### 4.1 Ablauf

```
START → router ──(direct)──────────────▶ answer → END
           └──(research)─▶ research ─▶ answer ─▶ grader ─(ok)──▶ END
                              ▲                    │
                              └──(Lücke, < 2 Runden)┘
                                     (Lücke, 2 Runden erreicht) ─▶ END, grounded=false
```

### 4.2 Knoten

| Knoten | Aufgabe | Ausgabe |
|---|---|---|
| `router` | Klassifiziert die letzte Nutzernachricht: braucht sie Dokumentwissen (`research`) oder nicht (`direct`: Smalltalk, Fragen zum bisherigen Gespräch)? Structured Output. | `route` |
| `research` | Tool-aufrufender Agent. Formuliert eine oder mehrere Suchanfragen **auf Englisch** (Sprache der Dokumente, auch bei deutschen Fragen; bei Folgefragen mit Gesprächskontext aufgelöst), ruft `search_documents` auf, max. **3 Tool-Aufrufe pro Runde**. Bei einer Wiederholung nutzt er das Feedback des Prüfers. | `evidence` (dedupliziert nach `chunk_id`) |
| `answer` | Schreibt die Antwort in der Sprache der Frage. Bei `research`: nur auf Basis von `evidence`, Belege als `[1]`, `[2]` … Ist `evidence` leer, sagt er das, statt zu raten. | `draft` |
| `grader` | LLM-Prüfer mit Structured Output: Ist jede Aussage in `draft` durch `evidence` gedeckt? | `grade` |

### 4.3 State

```python
class Evidence(BaseModel):
    chunk_id: str
    source: str        # Dateiname relativ zu data/docs
    page: int          # 1-basiert
    text: str
    score: float

class Grade(BaseModel):
    grounded: bool
    unsupported_claims: list[str]
    suggested_query: str | None

class AgentState(TypedDict):
    messages: Annotated[list[AnyMessage], add_messages]
    route: Literal["research", "direct"] | None
    evidence: list[Evidence]
    draft: str | None
    grade: Grade | None
    iterations: int    # Anzahl research-Runden in diesem Turn
```

`evidence`, `draft`, `grade`, `iterations` werden zu Beginn jedes Turns zurückgesetzt;
`messages` bleibt über den Checkpointer pro `thread_id` erhalten.

### 4.4 Modelle

- **Hauptmodell** für `research` und `answer`: Claude Sonnet (`CLAUDE_MODEL`, Standard `claude-sonnet-5-5`).
- **Schnelles Modell** für `router` und `grader`: Claude Haiku (`CLAUDE_FAST_MODEL`, Standard `claude-haiku-5-5`).
- Structured Output (Router, Prüfer) über `with_structured_output` mit Pydantic-Modellen.
- Prompts liegen zentral in einem Modul, nicht verstreut in den Knoten.

## 5. RAG und Ingestion

### 5.1 Ingestor (Ordner-Watcher)

- Überwacht `/data/docs` (Bind-Mount von `./data/docs`) rekursiv auf `*.pdf`.
- **PollingObserver** (Intervall 5 s, per ENV einstellbar): Bei Docker Desktop unter Windows
  kommen Dateisystem-Events aus Bind-Mounts nicht im Container an.
- **Entprellen:** Eine Datei wird erst verarbeitet, wenn ihre Größe über zwei Prüfungen gleich
  bleibt (Kopiervorgang abgeschlossen).
- **Abgleich beim Start:** Vergleicht alle PDFs auf der Platte mit dem Index (per
  SHA-256-Hash der Datei) und holt Neues, Geändertes und Gelöschtes nach.
- **Ereignisse:**
  - neu → indexieren
  - geändert (anderer Hash) → alte Chunks der Datei löschen, neu indexieren
  - gelöscht → Chunks der Datei löschen
  - umbenannt → wie gelöscht + neu
- Fehler bei einer Datei (z. B. kaputtes PDF, kein Text extrahierbar) werden geloggt und
  übersprungen, der Watcher läuft weiter.
- Zusätzlich `python -m assistant.ingest --once` für einen einmaligen Lauf (Tests, Debugging).

### 5.2 Verarbeitung

1. Text pro Seite mit `pypdf` extrahieren (Seitenzahl bleibt erhalten).
2. Chunking pro Seite mit `RecursiveCharacterTextSplitter`: ~1000 Zeichen, 150 Überlappung.
   Chunks gehen nicht über Seitengrenzen (dadurch sind Seitenangaben exakt).
3. Embeddings lokal in Batches mit `fastembed` (`BAAI/bge-base-en-v1.5`).
4. Upsert nach Qdrant.

Suchanfragen bekommen den von BGE v1.5 empfohlenen Präfix
`Represent this sentence for searching relevant passages: `, Dokument-Chunks nicht
(asymmetrische Suche: kurze Frage gegen langen Abschnitt).

Dokumente und Suchanfragen müssen mit **demselben Modell** eingebettet werden. Ein Modellwechsel
bedeutet: Collection löschen und neu indexieren.

### 5.3 Qdrant

- Collection `company_docs`, Cosine-Distanz, Dimension 768 (aus Config, muss zum Modell passen;
  beim Start prüfen und bei Abweichung mit klarer Fehlermeldung abbrechen).
- Point-ID: `uuid5(source + ":" + chunk_index)` – deterministisch, Upserts sind idempotent.
- Payload: `source`, `page`, `chunk_index`, `text`, `file_hash`, `indexed_at`.
- Payload-Index auf `source` (für Filter und Löschen).

## 6. MCP-Server `mcp-docs`

| Tool | Parameter | Rückgabe |
|---|---|---|
| `search_documents` | `query: str`, `top_k: int = 5` (max 20), `source: str \| None = None` | Liste von `{chunk_id, source, page, text, score}` |
| `list_documents` | – | Liste von `{source, pages, chunks, indexed_at}` |

- Tool-Beschreibungen sind so geschrieben, dass ein LLM sie ohne weiteren Kontext korrekt nutzt.
- Der Server macht selbst keine LLM-Aufrufe, nur lokale Embeddings für die Suchanfrage.

## 7. API und UI

### 7.1 Endpunkte

| Methode | Pfad | Zweck |
|---|---|---|
| `GET` | `/` | Chat-UI (statische Seite) |
| `POST` | `/api/chat` | Body `{thread_id?: str, message: str}` → SSE-Stream |
| `GET` | `/api/threads/{thread_id}` | Nachrichtenverlauf eines Gesprächs |
| `GET` | `/api/documents` | Indexierte Dokumente (über MCP `list_documents`) |
| `GET` | `/health` | Prüft Qdrant und MCP-Server, ohne Auth |

Alle `/api/*`-Routen verlangen den Header `X-API-Key` (Wert aus ENV `API_KEY`).

### 7.2 SSE-Ereignisse von `/api/chat`

| Event | Daten | Bedeutung |
|---|---|---|
| `status` | `{node, message}` | z. B. „Durchsuche Dokumente …", „Prüfe Antwort …" |
| `token` | `{text}` | Textstück der aktuellen Antwort |
| `retry` | `{reason}` | Prüfer hat abgelehnt; UI verwirft den bisherigen Antworttext |
| `sources` | `[{n, source, page, text}]` | Belege zu den `[n]`-Markierungen |
| `done` | `{thread_id, grounded}` | Ende; `grounded=false` → UI zeigt Hinweis |
| `error` | `{message}` | Fehler, Stream endet |

### 7.3 Chat-UI

Eine einzige HTML-Seite mit Vanilla-JS, von FastAPI ausgeliefert, kein Build-Schritt.
Zeigt: Gesprächsverlauf, Statuszeile während der Agenten arbeiten, gestreamte Antwort,
aufklappbare Quellen (Datei, Seite, Textauszug), Hinweis bei nicht vollständig belegten
Antworten, Button „Neues Gespräch", Liste der indexierten Dokumente. Der API-Key wird
einmal abgefragt und im `localStorage` gespeichert.

## 8. Konfiguration (`.env`)

```
ANTHROPIC_API_KEY=
CLAUDE_MODEL=claude-sonnet-5-5
CLAUDE_FAST_MODEL=claude-haiku-5-5
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIMENSIONS=768
EMBEDDING_CACHE_DIR=/models
CHUNK_SIZE=1000
CHUNK_OVERLAP=150
QDRANT_URL=http://qdrant:6333
QDRANT_COLLECTION=company_docs
MCP_DOCS_URL=http://mcp-docs:8001/mcp
DOCS_DIR=/data/docs
WATCH_POLL_SECONDS=5
SQLITE_PATH=/data/state/checkpoints.sqlite
API_KEY=
LOG_LEVEL=INFO
```

`.env.example` liegt im Repo, `.env` nie.

## 9. Qualität

### 9.1 Tests (`pytest`)

- Laufen **ohne Netzwerk und ohne API-Key**: Fake-Chat-Modelle (LangChain `GenericFakeChatModel`
  o. ä.), Fake-Embeddings (kein Modell-Download in Tests), Qdrant im In-Memory-Modus von
  `qdrant-client`, kleine Test-PDFs per `fpdf2` erzeugt.
- Abgedeckt: PDF-Extraktion und Chunking, Indexieren/Löschen/Ändern, Watcher-Logik
  (Abgleich, Entprellen), MCP-Tools (In-Process-Client), Routing und Schleifenbegrenzung des
  Graphen, SSE-Format und Auth der API.

### 9.2 Eval-Set

- Fragen kommen aus dem FinanceBench-Open-Sample (nur die zu den ausgewählten Berichten, siehe
  §9.3), jeweils mit Referenzantwort, Datei und Belegseite. Dazu 3 eigene Fragen, die die
  Dokumente **nicht** beantworten (Erwartung: „nicht gefunden"), in `eval/extra_questions.yaml`.
- `python -m eval.run` läuft gegen die echte Umgebung (Claude + laufendes Qdrant) und misst:
  - **Retrieval-Trefferquote@5:** Anteil der Fragen, bei denen die Belegseite in `evidence` ist
  - **Antwortkorrektheit:** LLM-Richter (Haiku) vergleicht Antwort mit Referenzantwort
  - **Belegquote:** Anteil der Antworten mit `grounded=true`
  - korrektes „nicht gefunden" bei den eigenen Zusatzfragen
- Optional `--limit N`, um Kosten beim Ausprobieren klein zu halten.
- Ergebnis als Tabelle in der Konsole und als JSON unter `eval/results/`.

### 9.3 Datensatz: FinanceBench

- Quelle: Open Sample von FinanceBench (Patronus AI) auf GitHub/Hugging Face: 150 Fragen zu
  10-K-Berichten von US-Firmen, mit Referenzantwort und Belegstelle samt Seitenzahl.
- **Lizenz CC BY-NC 4.0** (nicht kommerziell): Für ein Portfolio in Ordnung, aber die PDFs und
  Fragen werden **nicht ins Repo eingecheckt**. `scripts/fetch_financebench.py` lädt sie herunter.
- **Auswahl:** die 10–15 Berichte mit den meisten Fragen im Open Sample (Anzahl per Argument).
  Das hält Indexierzeit und Eval-Kosten klein. Das Skript schreibt die PDFs nach `data/docs/`
  und die passenden Fragen nach `eval/financebench_questions.jsonl`.
- Bekannte Schwäche: Viele Fragen beziehen sich auf Tabellen, die `pypdf` nur als Fließtext
  extrahiert. Das Eval-Set macht sichtbar, wie stark das schadet (Ansatz für v2).
- Die Seitennummern im Datensatz werden beim ersten Lauf gegen unsere Extraktion geprüft
  (0- oder 1-basiert), damit die Trefferquote korrekt gemessen wird.

## 10. Akzeptanzkriterien v1

1. `docker compose up` startet alle vier Services; `/health` meldet nach < 60 s `ok`.
2. Eine PDF in `./data/docs` ist nach < 30 s über `search_documents` auffindbar;
   Löschen der Datei entfernt ihre Treffer.
3. Eine FinanceBench-Frage liefert eine Antwort mit `[n]`-Belegen, die auf die richtige Datei
   und Seite zeigen – auch wenn die Frage auf Deutsch gestellt wird.
4. Eine Frage, die die Dokumente nicht beantworten, führt zu „nicht gefunden" statt zu einer
   erfundenen Antwort.
5. Folgefragen („Und wie ist das bei Teilzeit?") funktionieren und überleben einen Neustart
   des `api`-Containers.
6. Der Graph macht nie mehr als 2 Recherche-Runden pro Frage.
7. `uv run pytest` läuft grün ohne Netzwerk; `uv run ruff check` ist sauber.
8. Das Eval-Set erreicht Retrieval-Trefferquote@5 ≥ 0,7 (Startziel; FinanceBench ist wegen der
   Tabellen schwer, der Wert wird nach dem ersten Lauf neu bewertet).
9. Der MCP-Server lässt sich zusätzlich aus einem externen MCP-Client (z. B. MCP Inspector) nutzen.

## 11. Von mir gesetzte Standards (bitte prüfen)

Diese Punkte waren nicht abgefragt; ich habe sie festgelegt:

- **Chat-UI als statische HTML-Seite** statt Chainlit: kein zusätzlicher Container, keine
  zweite Stelle, die den Graphen aufruft.
- **Streaming trotz Prüfschritt:** Antworttokens werden live gestreamt; lehnt der Prüfer ab,
  kommt ein `retry`-Event und die UI ersetzt den Text. Alternative wäre, erst nach der Prüfung
  zu streamen (langsamer gefühlt, aber nie „zurückgenommene" Antworten).
- **Ein Image für alle eigenen Services** statt je eines pro Service.
- **Kein Tracing** (LangSmith/Langfuse) in v1; strukturiertes Logging reicht. LangSmith ließe
  sich später per ENV zuschalten.
- **Chunk-Größe 1000/150 Zeichen** als Startwert; das Eval-Set ist da, um das zu justieren.

## 12. Entscheidungen

| Datum | Entscheidung |
|---|---|
| 2026-12-15 | Router-Muster statt Supervisor (testbar, günstiger, feste Schleifengrenze) |
| 2026-12-15 | Ordner-Watcher statt CLI/Upload |
| 2026-12-15 | Claude (Sonnet + Haiku) statt Azure OpenAI; Azure ggf. in v2 |
| 2026-12-15 | Lokale Embeddings `bge-base-en-v1.5` über fastembed |
| 2026-12-15 | FinanceBench (Auszug) statt erfundener Dokumente |
| 2026-12-15 | Kein naiver RAG-Vergleich im Eval (vorerst) |
| 2026-12-15 | Phase 0: BGE-Query-Präfix für Suchanfragen (fastembed setzt ihn nicht selbst) |
| 2026-12-15 | Phase 0: `max_tokens` fest im Code (Sonnet 16 000, Haiku 4 096), keine `temperature` (Claude 5.5 erlaubt nur Standardwerte) |
