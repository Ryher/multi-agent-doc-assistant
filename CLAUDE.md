# CLAUDE.md

Multi-Agent-Dokumentenassistent: LangGraph (router → research → answer → grader) mit Claude,
RAG auf PDFs (FinanceBench-10-Ks) in Qdrant mit lokalen Embeddings (`bge-base-en-v1.5` via fastembed),
Dokumentensuche als MCP-Server, FastAPI + statische Chat-UI, Docker Compose.

- **Was gebaut wird:** [SPEC.md](SPEC.md) – bei Widersprüchen gilt die SPEC; Änderungen dort zuerst.
- **Wo wir stehen:** [PLAN.md](PLAN.md) – Phasen der Reihe nach, Haken erst setzen, wenn geprüft.
- **Protokoll:** [FORTSCHRITT.md](FORTSCHRITT.md) – nach jeder Phase Zusammenfassung dort (nicht im Chat):
  gebaut, geprüft, Konzepte erklärt, SPEC-Abweichungen, offene Punkte. Dann Commit auf `main`.
- SPEC-Abweichungen beim Bauen: SPEC direkt anpassen und in SPEC §12 + FORTSCHRITT.md vermerken.

## Befehle

```
uv sync                                  # Abhängigkeiten
uv run pytest                            # Tests (offline, ohne API-Key)
uv run ruff check --fix && uv run ruff format
uv run python scripts/fetch_financebench.py   # PDFs + Fragen laden
uv run python -m assistant.ingest --once # einmal indexieren
uv run python -m assistant.mcp_server    # MCP-Server lokal
uv run uvicorn assistant.api.main:app --reload
docker compose up --build
uv run python -m eval.run --limit 10     # Eval gegen echte Dienste (kostet API-Guthaben)
```

## Regeln

- Code, Bezeichner und Commits auf Englisch; Doku und UI-Texte auf Deutsch.
- Konfiguration nur über `assistant.config.Settings`, nie `os.environ` direkt.
- Tests machen keine Netzwerk- oder API-Aufrufe und laden kein Embedding-Modell: Fake-Chat-Modelle,
  `FakeEmbedder`, `QdrantClient(":memory:")`. Modelle, Embedder und Tools werden injiziert.
- Der Graph greift nur über MCP auf Dokumente zu, nie direkt auf Qdrant.
- Prompts nur in `graph/prompts.py`.
- Keine neue Abhängigkeit ohne Grund; keine AGPL-Pakete (z. B. kein PyMuPDF).
- FinanceBench-Daten (PDFs, Fragen) nie einchecken: Lizenz CC BY-NC 4.0.
- Bei Claude-API-Details (Modell-IDs, Structured Output, Tool Use) den `claude-api`-Skill nutzen,
  nicht aus dem Gedächtnis.
- Nach jeder Änderung: `pytest` und `ruff check` grün, bevor ein Schritt als erledigt gilt.

## Stolperfallen

- Windows: Der Watcher muss `PollingObserver` nutzen (Docker-Desktop-Bind-Mounts liefern keine
  Dateievents). Pfade mit `pathlib`.
- `.env` enthält den Anthropic-Key: Hooks blockieren jeden Zugriff darauf – nicht umgehen.
- Embedding-Dimension (768) muss zur Qdrant-Collection passen; Modellwechsel = neu indexieren.
- Lokal `127.0.0.1` statt `localhost` in URLs (Windows: `localhost` kostet ~2 s pro Anfrage).
- Ohne Docker: Qdrant als Windows-Binary unter `.cache/qdrant-bin*/` (Env-Vars `QDRANT__SERVICE__HTTP_PORT`,
  `QDRANT__STORAGE__STORAGE_PATH`); es legt `.qdrant-initialized` ins Arbeitsverzeichnis – nicht committen.
- LangChain/LangGraph/MCP-APIs ändern sich schnell: im Zweifel die installierte Version prüfen.
