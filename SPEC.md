# SPEC – Multi-Agent-Dokumentenassistent

> Status: **v1 umgesetzt** · 2026-12-15 (Claude statt Azure, lokale BGE-Embeddings, FinanceBench) –
> alle Akzeptanzkriterien (§10) erfüllt, siehe [FORTSCHRITT.md](FORTSCHRITT.md)

## 1. Ziel

Ein Assistent beantwortet Fragen zu Firmendokumenten (PDF) mit Quellenangaben.
Als Dokumente dienen echte Finanzberichte (überwiegend 10-K, dazu 10-Q und Earnings Releases) aus dem öffentlichen Datensatz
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
| Embeddings | `BAAI/bge-base-en-v1.5` (768 Dim.), lokal auf der CPU über `fastembed` (ONNX, kein PyTorch; fastembed lädt die optimierte Fassung `Qdrant/bge-base-en-v1.5-onnx-Q`) |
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
| `mcp-docs` | MCP-Server mit Suchtools, bettet Suchanfragen ein | 8001 (intern; Host nur `127.0.0.1`) |
| `ingestor` | Überwacht `./data/docs`, indexiert PDFs | – |
| `api` | FastAPI, Graph, Chat-UI, Volume `api_data` (SQLite) | 8000 (nach außen) |

`mcp-docs` und `ingestor` laden dasselbe Embedding-Modell. Es wird beim ersten Start einmal
heruntergeladen (~200 MB) und im gemeinsamen Volume `models_cache` zwischengespeichert
(`mcp-docs` zuerst, der Ingestor startet erst, wenn `mcp-docs` gesund ist).

`mcp-docs` ist zusätzlich unter `127.0.0.1:8001` auf dem Host erreichbar (nur lokal, nicht im
Netzwerk) – für den Eval-Lauf und lokale MCP-Clients wie Claude Desktop.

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
    grounded: bool | None  # Endergebnis des Turns: Prüfer-Urteil; False nach 2 abgelehnten Runden; True bei direct
```

Alle Felder außer `messages` werden zu Beginn jedes Turns (im Router) zurückgesetzt;
`messages` bleibt über den Checkpointer pro `thread_id` erhalten. In `messages` landet pro Turn
nur die **finale** Antwort als `AIMessage` – verworfene Entwürfe und Tool-Verkehr nicht. Die
finale `AIMessage` trägt `additional_kwargs = {"sources": [...], "grounded": bool}`, damit
`/api/threads/{id}` auch für alte Antworten Quellen zeigen kann. Der Checkpointer bekommt den
Serializer `checkpoint_serde()` (registriert `Evidence`/`Grade` für die Deserialisierung).

**Recherche ohne Suche gibt es nicht:** Ruft das Modell in einer Runde `search_documents` nicht
auf, wird es einmal ausdrücklich dazu aufgefordert; tut es das wieder nicht, sucht der Knoten
selbst mit der letzten Nutzerfrage. Beides zählt zum Limit von 3 Aufrufen.

### 4.4 Modelle

- **Hauptmodell** für `research` und `answer`: Claude Sonnet (`CLAUDE_MODEL`, Standard `claude-sonnet-5-5`).
- **Schnelles Modell** für `router` und `grader`: Claude Haiku (`CLAUDE_FAST_MODEL`, Standard `claude-haiku-5-5`).
- Structured Output (Router, Prüfer) über `with_structured_output(..., method="json_schema")`
  mit Pydantic-Modellen (nicht die LangChain-Standardmethode per erzwungenem Tool-Aufruf, die
  Claude 5.5 nicht unterstützt).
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
- Indexieren ersetzt ein Dokument immer komplett (übrig gebliebene Chunks einer längeren alten
  Fassung werden gelöscht). `file_hash` wird erst geschrieben, wenn alle Chunks drin sind – ein
  abgebrochener Lauf wird beim nächsten Abgleich also wiederholt.
- **Entprellen genauer:** Größe und Änderungszeit müssen über zwei Prüfungen im Abstand von
  mindestens `WATCH_POLL_SECONDS` gleich bleiben; jede neue Änderung startet die Wartezeit neu.
  Von Windows noch gesperrte Dateien (`PermissionError`) werden bis zu 5-mal erneut versucht.
- **Kaputte neue Fassung:** Lässt sich eine geänderte Datei nicht lesen, wird die alte indexierte
  Fassung gelöscht – der Index antwortet nie aus Inhalten, die so nicht mehr auf der Platte liegen.
- **Fehlender Ordner:** Existiert `DOCS_DIR` nicht (z. B. Mount fehlt), bricht der Abgleich ab,
  statt den ganzen Index zu leeren.
- **Start-Reihenfolge:** Der Watcher macht seinen ersten Schnappschuss vor dem Start-Abgleich,
  damit Dateien, die während der langen Erstindexierung dazukommen, nicht verloren gehen.
- **Fortschritt:** Große Dateien loggen alle 15 s Stand, Prozent und Restzeit.
- **Exit-Codes** von `--once`: 0 ok, 1 mind. eine Datei fehlgeschlagen, 2 Setup-Problem, 130 Abbruch.
- **Dauer:** Auf der CPU braucht `bge-base` ca. 0,15 s pro Chunk (≈ 0,75 s pro Berichtsseite).
  Die erste Indexierung aller 12 Berichte (~2 200 Seiten) dauert daher ~20–25 Minuten; danach
  liegt alles im Qdrant-Volume, Neustarts indexieren nichts neu.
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
- Rückgabe: `structuredContent = {"result": [...]}` plus genau ein Textblock mit derselben Liste
  als JSON (bei leerem Ergebnis stattdessen ein Hinweistext, z. B. Dateiname mit
  `list_documents` prüfen). Unbekannte `source` → leere Liste, kein Fehler.
- Streamable HTTP läuft zustandslos (`stateless_http=True`) unter `/mcp`, gebunden an
  `0.0.0.0:8001` (bei `127.0.0.1` würde FastMCPs DNS-Rebinding-Schutz den Docker-Hostnamen
  `mcp-docs` ablehnen).
- `GET /health` → 200 `{"status":"ok","qdrant":"ok","collection":...}`, sonst 503 – für den
  Docker-Healthcheck. Beim Start wartet der Server bis zu 60 s auf Qdrant und wärmt das
  Embedding-Modell einmal auf.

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

Festgelegt beim Bau der UI (Phase 6):
- **`thread_id` erzeugt der Client** (UUID, im `localStorage`) und schickt sie immer mit; der
  Server akzeptiert beliebige vom Client gewählte IDs. Ohne `thread_id` erzeugt der Server eine.
- **`GET /api/threads/{id}`** liefert
  `{thread_id, messages: [{role: "user"|"assistant", content, sources?, grounded?}]}` – Quellen und
  `grounded` aus `additional_kwargs` der finalen Antworten (§4.3). Unbekannter Thread → 404.
- **`GET /api/documents`** liefert eine Liste `[{source, pages, chunks, indexed_at}]`.
- `index.html` nutzt relative Pfade (`api/chat`), funktioniert also auch unter einem Unterpfad.

Festgelegt beim Bau der API (Phase 5):
- Ist `API_KEY` auf dem Server nicht gesetzt, antworten alle `/api/*`-Routen mit **503** – die
  API ist nie versehentlich offen.
- `thread_id` muss `[A-Za-z0-9_.:-]{1,128}` entsprechen, `message` 1–8000 Zeichen; leere
  `thread_id` gilt als fehlend.
- Pro Thread läuft höchstens ein Turn gleichzeitig; eine parallele Anfrage bekommt ein `error`-Event.
- `GET /health` → `{status: "ok"|"degraded", api, mcp, qdrant, collection?}`, 503 wenn degraded.
- Ist der MCP-Server beim Start nicht erreichbar, wartet die API bis zu 60 s und beendet sich
  dann (Neustart übernimmt Docker), statt ohne Tools zu laufen.

### 7.2 SSE-Ereignisse von `/api/chat`

| Event | Daten | Bedeutung |
|---|---|---|
| `status` | `{node, message}` | z. B. „Durchsuche Dokumente …", „Prüfe Antwort …" |
| `token` | `{text}` | Textstück der aktuellen Antwort |
| `retry` | `{reason}` | Prüfer hat abgelehnt; UI verwirft den bisherigen Antworttext |
| `sources` | `[{n, source, page, text}]` | Belege zu den `[n]`-Markierungen |
| `done` | `{thread_id, grounded}` | Ende; `grounded=false` → UI zeigt Hinweis |
| `error` | `{message}` | Fehler, Stream endet |

`sources` kommt nur, wenn es Belege gibt (nicht beim direkten Weg). Die zweite Recherche-Runde
meldet „Suche weitere Belege …“. Nach 15 s Stille sendet der Server einen `: keep-alive`-Kommentar;
trennt der Client die Verbindung, wird der Graph-Lauf abgebrochen.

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
    (jede Suche liefert die Top 5; `evidence` sammelt alle Suchen eines Turns). Zusätzlich
    gemessen und strenger: Belegseite unter den 5 bestbewerteten Einträgen der gesammelten
    `evidence` sowie „Belegseite in der Antwort zitiert“.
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
- **Seitennummern:** `evidence_page_num` im Datensatz ist 0-basiert (an allen 64 Belegen gegen
  `pypdf` geprüft). Unsere Seite = Datensatz-Seite + 1; die Fragen-Datei speichert beides.
- **Aktuelle Auswahl (N = 12):** 12 Berichte, 2 158 Seiten, 52 Fragen. Die Regel „meiste Fragen“
  wählt auch zwei 10-Qs und eine Earnings-Mitteilung (Ulta Beauty) – bewusst so gelassen.

## 10. Akzeptanzkriterien v1

1. `docker compose up` startet alle vier Services; `/health` meldet nach < 60 s `ok` (ab dem
   zweiten Start; beim ersten Start kommt der einmalige Modell-Download von ~200 MB dazu).
2. Eine kleine PDF (≤ 10 Seiten) in `./data/docs` ist nach < 30 s über `search_documents`
   auffindbar; große Berichte entsprechend länger (§5.1). Löschen der Datei entfernt ihre Treffer.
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
| 2026-12-15 | Phase 1: Akzeptanzkriterium 2 auf kleine PDFs beschränkt; Indexierdauer großer Berichte dokumentiert (§5.1) |
| 2026-12-15 | Phase 1: Auswahl enthält auch 10-Q/Earnings; Datensatz-Seiten 0-basiert (§9.3) |
| 2026-12-15 | Phase 4: State-Feld `grounded`; nur finale Antwort in der Historie, mit Quellen in `additional_kwargs` (§4.3) |
| 2026-12-15 | Phase 4: Structured Output per `json_schema`; Recherche erzwingt mindestens eine Suche (§4.3, §4.4) |
| 2026-12-15 | Phase 6: Client erzeugt `thread_id`; Antwortformate von `/api/threads/{id}` und `/api/documents` festgelegt (§7.1) |
| 2026-12-15 | Phase 3: MCP-Rückgabeformat, zustandsloses HTTP, `/health` am MCP-Server (§6) |
| 2026-12-15 | Phase 2: Entprell-Regel, Umgang mit gesperrten/kaputten Dateien und fehlendem Ordner, Exit-Codes (§5.1) |
| 2026-12-15 | Phase 5: API ohne `API_KEY` geschlossen (503), Validierung, ein Turn pro Thread, Keep-alive/Abbruch, `/health`-Format (§7) |
| 2026-12-15 | Phase 7: MCP-Port 8001 an `127.0.0.1` veröffentlicht (Eval, lokale MCP-Clients) (§3) |
| 2026-12-15 | Frühere Antworten gehen ohne `[n]`-Marker an die Modelle (Nummern zeigten auf alte Belegliste) |
| 2026-12-15 | Phase 9: Bricht ein Turn ab (Client trennt, Fehler), wird die unbeantwortete Frage wieder aus dem Thread entfernt |
| 2026-12-15 | Phase 8: Eval-Lauf 1 erfüllt Kriterium 8 (0,846). Prompt-Verbesserungen für Rechenfragen entworfen, aber zurückgenommen, weil das Budget für einen Vergleichslauf fehlte – nur Gemessenes bleibt im Code |
| 2026-12-15 | Lokal (außerhalb Docker) `127.0.0.1` statt `localhost` in URLs: unter Windows kostet `localhost` ~2 s pro Anfrage (IPv6-Fehlversuch) |
