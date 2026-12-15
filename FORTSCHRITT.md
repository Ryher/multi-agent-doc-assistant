# Fortschritt

Laufendes Protokoll der Umsetzung. Neueste Phase oben. Jede Phase hat: Was gebaut wurde, wie es
geprüft wurde, was dabei zu verstehen ist, Abweichungen von der SPEC und offene Punkte.

## Für dich offen

- [ ] Docker Desktop installieren (nötig ab Phase 2 für Qdrant, Phase 7 für `docker compose`)
- [ ] `.env` im Projektordner anlegen mit `ANTHROPIC_API_KEY=...` (nötig ab Phase 4)
- [ ] Git-Remote anlegen und mir die URL geben, dann pushe ich die lokalen Commits

## Arbeitsweise

- Phasen aus [PLAN.md](PLAN.md) werden der Reihe nach von Subagenten gebaut und von mir geprüft.
- Pro abgeschlossener Phase ein lokaler Commit auf `main`.
- Weicht etwas beim Bauen von der [SPEC.md](SPEC.md) ab, wird die SPEC angepasst und die
  Entscheidung in SPEC §12 und hier vermerkt.

---

## Phase 1 – RAG-Kern

*In Arbeit.*

---

## Phase 0 – Gerüst ✅ (2026-12-15)

### Gebaut
- Git-Repo, `.gitignore` (schützt `.env`, FinanceBench-Daten, Laufzeitdaten)
- `uv`-Projekt mit Python 3.12.16, `pyproject.toml`, `uv.lock` (exakte Versionen aller Pakete)
- [src/assistant/config.py](src/assistant/config.py): alle Einstellungen an einer Stelle, gelesen aus `.env`
- [src/assistant/llm.py](src/assistant/llm.py): erzeugt Sonnet (Hauptmodell) und Haiku (schnelles Modell)
- [src/assistant/embeddings.py](src/assistant/embeddings.py): Schnittstelle `Embedder`, echte
  Implementierung mit `bge-base-en-v1.5` und `FakeEmbedder` für Tests
- [.env.example](.env.example): Vorlage aller Variablen mit Kommentaren
- 23 Tests

### Geprüft
`uv run pytest` → 23 grün (offline, ohne Key) · `ruff check` und `ruff format --check` sauber.

### Wichtige Versionen
langgraph 1.3.3 · langchain-anthropic 1.9.1 · langchain-mcp-adapters 0.3.2 · mcp 1.30.0 ·
qdrant-client 1.20.1 · fastembed 0.10.0 · fastapi 0.168.1

### Zum Verstehen
- **Lockfile:** `uv.lock` hält fest, welche Paketversion genau installiert wird. Docker-Build,
  dein Rechner und meiner bekommen dadurch identische Umgebungen.
- **Settings-Klasse:** Statt überall `os.environ["..."]` zu lesen, gibt es ein Objekt mit
  Typen und Standardwerten. Ein Tippfehler im Namen fällt sofort auf; Secrets (`SecretStr`)
  tauchen nie versehentlich in Logs auf.
- **Schnittstelle + Fake (Dependency Injection):** Der restliche Code kennt nur „irgendein
  `Embedder`“. In Tests steckt man den `FakeEmbedder` hinein (schnell, kein Download), im
  echten Betrieb das BGE-Modell. Dasselbe Prinzip gilt später für LLM und MCP-Tools – deshalb
  laufen alle Tests ohne Netz und ohne Kosten.
- **Lazy Loading:** Das Embedding-Modell (~200 MB) wird erst beim ersten echten Gebrauch
  geladen, nicht schon beim Import. Sonst würde jeder Test und jeder Start es herunterladen.
- **Query-Präfix bei BGE:** BGE wurde so trainiert, dass Suchanfragen mit „Represent this
  sentence for searching relevant passages:“ beginnen, Dokumente aber nicht. Kurze Frage und
  langer Textabschnitt landen so besser nebeneinander im Vektorraum.

### Abweichungen / Entscheidungen (in SPEC §12 eingetragen)
- BGE-Query-Präfix ergänzt (SPEC §5.2).
- `max_tokens` fest im Code (Sonnet 16 000, Haiku 4 096); ohne Angabe würde langchain das
  Modellmaximum (128 000) setzen. Keine `temperature`: Claude 5.5 akzeptiert nur Standardwerte.
- ruff formatiert inzwischen auch Markdown – für `*.md` abgeschaltet, damit Doku-Codebeispiele
  nicht umformatiert werden.

### Hinweis für dich
VS Code zeigt evtl. „Paket nicht installiert“: Unten rechts als Python-Interpreter
`.venv\Scripts\python.exe` auswählen. Nach einem VS-Code-Neustart ist `uv` auch im Terminal bekannt.
