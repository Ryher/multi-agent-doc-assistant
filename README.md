# Multi-Agent-Dokumentenassistent

Ein Assistent, der Fragen zu Finanzberichten beantwortet – mit Quellenangabe bis auf die Seite.
Mehrere Agenten arbeiten in einem **LangGraph**-Graphen zusammen: Ein Router entscheidet, ob
recherchiert werden muss, ein Recherche-Agent durchsucht die PDFs über einen **MCP-Server**, ein
Antwort-Agent schreibt die Antwort mit Belegen, und ein Prüfer kontrolliert, ob jede Aussage
belegt ist – sonst wird nachrecherchiert.

**Claude** (Sonnet + Haiku) · **LangGraph** · **MCP** · **Qdrant** · lokale Embeddings
(`bge-base-en-v1.5`) · **FastAPI** mit Streaming · **Docker Compose**

![Chat-UI: Smalltalk wird direkt beantwortet, Dokumentfragen mit Recherche und Quellen; rechts die indexierten Berichte](docs/screenshot.png)

## Ergebnis auf FinanceBench

Gemessen auf 12 echten Finanzberichten (10-K/10-Q, 2 158 Seiten) aus dem öffentlichen Benchmark
[FinanceBench](https://github.com/patronus-ai/financebench) – 52 Fragen mit Referenzantwort und
Belegseite plus 3 Fragen, die die Dokumente nicht beantworten können:

| Metrik | Ergebnis |
|---|---|
| Richtige Belegseite gefunden | **84,6 %** |
| Antwort korrekt (LLM-Richter gegen Referenzantwort) | **65,4 %** |
| Antwort korrekt oder teilweise korrekt | 84,6 % |
| Unbeantwortbare Fragen korrekt mit „nicht gefunden“ beantwortet | **3 / 3** |
| Ø Antwortzeit · Kosten für alle 55 Fragen | 16,5 s · ~2,40 $ |

Die meisten Fehler entstehen nicht bei der Suche, sondern beim Auswerten – etwa wenn eine
Kennzahl nicht berechnet wird, weil ein Eingangswert in einer anderen Tabelle steht. Details und
Fehleranalyse: [FORTSCHRITT.md › Phase 8](FORTSCHRITT.md#phase-8--eval--2026-12-15).

## Architektur

```
                    ┌──────────────────────────────────────────┐
 Browser ──HTTP──▶  │ api  (FastAPI + Chat-UI + LangGraph)     │
   (SSE-Stream)     │   router → research → answer → grader    │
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
                 │ (Watcher)    │       │ Vektordatenbank │
                 └──────────────┘       └─────────────────┘
```

### Der Agenten-Graph

```
Frage → router ─(kein Dokumentwissen nötig)───────────▶ answer → Ende
          └─(braucht Dokumente)─▶ research ─▶ answer ─▶ grader ─(belegt)─▶ Ende
                                     ▲                    │
                                     └──(Lücke, max. 2×)──┘
```

| Agent | Modell | Aufgabe |
|---|---|---|
| `router` | Haiku | Braucht die Frage die Dokumente – oder ist es Smalltalk / eine Frage zum Gespräch? |
| `research` | Sonnet | Formuliert selbstständig englische Suchanfragen (auch bei deutschen Fragen und Folgefragen wie „Und 2021?“), ruft das MCP-Tool bis zu 3× auf |
| `answer` | Sonnet | Antwortet nur aus den gefundenen Stellen, in der Sprache der Frage, mit `[n]`-Belegen |
| `grader` | Haiku | Prüft jede Aussage gegen die Belege; bei Lücken zurück zur Recherche |

Der Ablauf ist ein fester Graph statt eines frei entscheidenden Supervisors: Jeder mögliche
Weg lässt sich mit Fake-Modellen testen, und Grenzen wie „höchstens 2 Recherche-Runden“ stehen
im Code statt nur im Prompt. Agentisch ist der Recherche-Knoten – dort, wo Flexibilität hilft.

### Warum MCP?

Die Dokumentensuche ist ein eigenständiger [MCP](https://modelcontextprotocol.io)-Server. Der
Graph greift nur über MCP auf die Dokumente zu – derselbe Server funktioniert deshalb auch in
Claude Desktop, Claude Code oder jedem anderen MCP-Client (lokal unter `http://127.0.0.1:8001/mcp`).

## Schnellstart

Voraussetzungen: [Docker Desktop](https://www.docker.com/products/docker-desktop/),
[uv](https://docs.astral.sh/uv/) und ein [Anthropic-API-Key](https://console.anthropic.com/).

```bash
# 1. Konfiguration
cp .env.example .env
#    in .env eintragen: ANTHROPIC_API_KEY=sk-ant-...  und  API_KEY=<frei wählbares Passwort>

# 2. Dokumente laden (12 Berichte + Fragen aus FinanceBench, ~27 MB)
uv run python scripts/fetch_financebench.py

# 3. Starten
docker compose up --build -d
```

Dann http://127.0.0.1:8000 öffnen und das `API_KEY`-Passwort eingeben.

- **Erster Start:** Das Embedding-Modell (~200 MB) wird einmal geladen, danach indexiert der
  Ingestor alle Berichte – auf der CPU etwa 25 Minuten. Fortschritt: `docker compose logs -f ingestor`.
  Fragen gehen schon währenddessen.
- **Spätere Starts** dauern unter einer Minute; Index, Modell und Gesprächsverläufe liegen in
  Docker-Volumes.
- **Eigene Dokumente:** PDF nach `data/docs/` kopieren – nach wenigen Sekunden durchsuchbar.
  Gelöschte Dateien verschwinden automatisch aus dem Index.
- **Stoppen:** `docker compose down` · **alles zurücksetzen:** `docker compose down -v`

## Was drinsteckt

- **Streaming-UI ohne Framework:** eine HTML-Datei, Statuszeile live pro Agent, Antwort Token für
  Token, klickbare `[n]`-Belege mit Textauszug, Hinweis bei nicht vollständig belegten Antworten.
- **Gesprächsgedächtnis** pro Thread über den LangGraph-SQLite-Checkpointer – übersteht Neustarts.
  Nur die finalen Antworten landen im Verlauf, verworfene Entwürfe nicht.
- **Ordner-Watcher** mit Polling (funktioniert auch auf Docker-Bind-Mounts unter Windows),
  Entprellen halb kopierter Dateien und SHA-256-Abgleich – unveränderte Dateien werden nie neu
  berechnet.
- **Lokale Embeddings** über fastembed (ONNX, kein PyTorch): keine Kosten und keine Daten an
  Dritte für die Suche.
- **Abgesichert:** API nur mit Key (ohne konfigurierten Key bleibt sie geschlossen),
  Modell- und Dokumenttexte werden in der UI nie als HTML ausgeführt, Container laufen nicht als root.

## Entwicklung

```bash
uv sync                      # Abhängigkeiten (Python 3.12)
uv run pytest                # ~250 Tests, offline – ohne API-Key, Netzwerk oder Modell-Download
uv run ruff check && uv run ruff format --check
uv run python -m eval.run --limit 10   # Eval gegen den laufenden Stack (kostet API-Guthaben)
```

Alle Agenten, Tools und das Embedding-Modell werden injiziert; Tests nutzen Fake-Modelle mit
festem Drehbuch, einen Fake-Embedder und Qdrant im Speicher.

```
src/assistant/
  graph/        LangGraph: Zustand, Prompts, Knoten, Aufbau
  mcp_server/   MCP-Server mit search_documents / list_documents
  rag/          PDF-Extraktion, Chunking, Qdrant-Speicher
  ingest/       Abgleich und Ordner-Watcher
  api/          FastAPI, SSE, Auth, Chat-UI (static/index.html)
eval/           Eval-Runner mit Metriken und LLM-Richter
scripts/        FinanceBench laden, ask.py, Smoke-Tests
```

## Dokumentation

- [SPEC.md](SPEC.md) – was gebaut wird, inkl. aller Entscheidungen (§12)
- [PLAN.md](PLAN.md) – Umsetzungsphasen
- [FORTSCHRITT.md](FORTSCHRITT.md) – Protokoll jeder Phase: was gebaut und wie geprüft wurde,
  Konzepte erklärt, gefundene Fehler

## Grenzen und Ideen für v2

- **Tabellen:** `pypdf` gibt Tabellen als Fließtext ohne Spaltenbezug aus – die häufigste Ursache
  für verfehlte Belegseiten. Kandidat: tabellenbewusste Extraktion.
- **Rechenfragen:** Den Recherche-Agenten jeden Eingangswert einer Kennzahl gezielt in Bilanz,
  GuV oder Kapitalflussrechnung suchen lassen; Ja/Nein-Fragen mit klarem Ja/Nein beantworten
  (entworfen, aber noch nicht gemessen).
- Hybrid-Suche (BM25 + Vektor) und Reranking, Tracing (z. B. LangSmith), Azure OpenAI als
  alternativer Anbieter.

## Daten und Lizenz der Daten

Die Dokumente und Fragen stammen aus dem Open Sample von
[FinanceBench](https://github.com/patronus-ai/financebench) (Patronus AI) unter
**CC BY-NC 4.0**. Sie sind nicht in diesem Repository enthalten; `scripts/fetch_financebench.py`
lädt sie herunter.
