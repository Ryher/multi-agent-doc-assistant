# Fortschritt

Laufendes Protokoll der Umsetzung. Neueste Phase oben. Jede Phase hat: Was gebaut wurde, wie es
geprüft wurde, was dabei zu verstehen ist, Abweichungen von der SPEC und offene Punkte.

## Für dich offen

- [x] Virtualisierung (SVM) im BIOS eingeschaltet, Docker läuft
- [x] `.env` mit `ANTHROPIC_API_KEY` und `API_KEY` angelegt
- [ ] Optional: API-Guthaben aufladen, falls du die v2-Prompt-Ideen (Phase 8) messen willst
  (ein voller Eval-Lauf kostet ~2,50 $)
- [x] Git-Remote angelegt: https://github.com/Ryher/multi-agent-doc-assistant (Phase 0 gepusht)

## Arbeitsweise

- Phasen aus [PLAN.md](PLAN.md) werden von Subagenten gebaut und von mir geprüft. Unabhängige
  Phasen laufen parallel: 1 + 4 + 6 gleichzeitig, danach 2 + 3, dann 5 → 7 → 8.
- Pro abgeschlossener Phase ein Commit auf `main`, danach Push nach GitHub.
- Weicht etwas beim Bauen von der [SPEC.md](SPEC.md) ab, wird die SPEC angepasst und die
  Entscheidung in SPEC §12 und hier vermerkt.

---

## Als Nächstes

- **v1 ist fertig.** Mögliche nächste Schritte stehen in der [README › Grenzen und Ideen für v2](README.md#grenzen-und-ideen-für-v2).

---

## Phase 9 – Abschluss ✅ (2026-12-15)

### Gemacht
- [README.md](README.md) für GitHub: Was es ist, Eval-Ergebnis, Architektur, Schnellstart, Grenzen
- **Offener Punkt aus Phase 5 behoben:** Bricht eine Anfrage ab (Browser zu, Fehler), wird die
  unbeantwortete Frage wieder aus dem Gespräch entfernt. Live geprüft: Anfrage nach 1 s
  abgebrochen → Server meldet „removed the unanswered question“, der Thread ist wieder leer.
  7 neue Tests, Gesamtsuite **252 grün**.

### Akzeptanzkriterien (SPEC §10) – Endkontrolle

| # | Kriterium | Ergebnis |
|---|---|---|
| 1 | Alle 4 Dienste starten, `/health` ok in < 60 s | ✅ erster Start ~45 s (inkl. Modell-Download), danach **14 s** |
| 2 | Kleine PDF nach < 30 s suchbar, Löschen entfernt sie | ✅ **6 s** / **6 s** |
| 3 | Antwort mit `[n]`-Belegen auf richtige Datei und Seite, auch auf Deutsch | ✅ Belegseite in 77 % der Eval-Antworten zitiert; deutsche Fragen live geprüft (UI, `ask.py`, API) |
| 4 | Unbeantwortbare Frage → „nicht gefunden“ | ✅ 3/3 im Eval |
| 5 | Folgefragen funktionieren und überleben API-Neustart | ✅ live im Docker-Stack geprüft |
| 6 | Nie mehr als 2 Recherche-Runden | ✅ im Code erzwungen, durch Tests abgesichert |
| 7 | `pytest` grün ohne Netzwerk, `ruff` sauber | ✅ 252 Tests, ruff sauber |
| 8 | Retrieval-Trefferquote ≥ 0,7 | ✅ **0,846** |
| 9 | MCP-Server aus externem Client nutzbar | ✅ Python-MCP-Client gegen den Container; lokal unter `http://127.0.0.1:8001/mcp` |

### Rückblick: Was beim echten Betrieb gefunden wurde (und in Tests nicht auffiel)
1. Englische Frage → deutsche Antwort (Prompt-Beispiel zog Richtung Deutsch)
2. Folgeantwort „korrigierte“ grundlos die vorige, weil alte `[n]`-Nummern auf eine neue
   Belegliste zeigten
3. `localhost` kostet unter Windows ~2 s pro Anfrage
4. Doppelte `API_KEY`-Zeile in der `.env`
5. Abgebrochene Anfragen hinterließen Fragen ohne Antwort

Gute Erinnerung: Fake-Modelle testen die *Logik* zuverlässig – wie sich das echte Modell und die
echte Umgebung verhalten, zeigt erst der Probelauf. Deshalb hatte jede Phase beides.

---

## Phase 8 – Eval ✅ (2026-12-15)

Voller Lauf gegen den Docker-Stack: **52 FinanceBench-Fragen + 3 unbeantwortbare Zusatzfragen**,
55/55 ohne Fehler, Kosten ~2,44 $, Ø 16,5 s pro Frage (Median 11,9 s), Ø 2,8 Suchaufrufe.

| Metrik | Ergebnis | Ziel |
|---|---|---|
| **Belegseite gefunden** (Retrieval-Trefferquote laut SPEC) | **84,6 %** | ≥ 70 % ✅ |
| Belegseite unter den 5 bestbewerteten Treffern (streng) | 61,5 % | – |
| Richtiges Dokument gefunden | 100 % | – |
| Belegseite in der Antwort zitiert | 76,9 % | – |
| **Antwort korrekt** (Haiku als Richter, Vergleich mit Referenz) | **65,4 %** | – |
| Antwort korrekt oder teilweise korrekt | 84,6 % | – |
| Antwort als belegt bewertet (`grounded`) | 88,5 % | – |
| **Unbeantwortbare Fragen → „nicht gefunden“** | **3/3 = 100 %** | ✅ |

Nach Fragetyp: *novel-generated* (offene Fragen) 81 % korrekt, *domain-relevant* (Analystenfragen
wie „Ist X kapitalintensiv?“) 61 %, *metrics-generated* (reine Kennzahlen, nur 3 Fragen) 33 %.

### Woran es scheitert (18 nicht ganz korrekte Antworten)
- **13× war die richtige Seite gefunden** – das Problem lag beim Auswerten, nicht beim Suchen:
  - Kennzahl nicht berechnet, weil *ein* Eingangswert fehlte (z. B. Capex aus der
    Kapitalflussrechnung wurde nicht gezielt gesucht) → „kann ich nicht berechnen“
  - Ja/Nein-Analystenfragen mit weicher Antwort („moderat“) statt klarem Ja/Nein
  - Andere, aber vertretbare Kennzahl-Definition (Lagerumschlag mit Durchschnitts- statt
    Endbestand) → Richter wertet „teilweise“
- **5× wurde die Belegseite nicht gefunden** – meist Tabellen, deren Zahlen `pypdf` ohne
  Spaltenbezug ausgibt (einmal z. B. vertauschte Vorzeichen beim Steuersatz).
- 1 Frage nennt gar keine Firma (FinanceBench setzt voraus, dass man das Dokument kennt) – der
  Assistent hat eine andere Firma gewählt. Das ist eher eine Eigenheit des Datensatzes.

### Zum Verstehen
- **Warum zwei Treffer-Metriken?** Der Recherche-Agent sucht oft mehrmals mit verschiedenen
  Formulierungen. Die SPEC-Metrik fragt: „War die Belegseite irgendwo in den gefundenen Stellen?“
  (84,6 %). Die strenge Variante fragt, ob sie unter den 5 *bestbewerteten* aller Funde war –
  Scores aus verschiedenen Suchanfragen sind aber nicht direkt vergleichbar, darum ist sie nur
  ein Zusatzwert.
- **LLM als Richter:** Haiku vergleicht jede Antwort mit der Referenzantwort und urteilt
  korrekt / teilweise / falsch, mit Begründung. Das ist günstig und skaliert, aber selbst nicht
  fehlerfrei – die Begründungen im JSON-Bericht lassen sich stichprobenartig prüfen.
- **Einordnung:** Im FinanceBench-Paper scheiterte GPT-4-Turbo mit einfachem RAG an rund 80 % der
  Fragen. Nicht direkt vergleichbar – wir haben 12 statt 360 Berichte im Index, das macht die
  Suche viel leichter –, aber es zeigt, wie schwer der Datensatz ist.

### Bewusst nicht gemacht
Ich hatte Prompt-Verbesserungen für die Rechenfragen entworfen (jeden Eingangswert einer Kennzahl
gezielt in der passenden Bilanz/GuV/Kapitalflussrechnung suchen; Kennzahl berechnen, statt wegen
anderer Bezeichnungen abzubrechen; Ja/Nein-Fragen mit klarem Ja/Nein beginnen). Für einen
Vergleichslauf reichte das API-Guthaben nicht – deshalb sind sie **zurückgenommen** und als
v2-Idee notiert. So stimmen Code und gemessene Zahlen überein.

Den vollständigen Bericht schreibt `uv run python -m eval.run` nach `eval/results/` (nicht im
Repo, weil er FinanceBench-Inhalte enthält).

---

## Phase 7 – Docker ✅ (2026-12-15)

### Im echten Stack geprüft

| Prüfung | Ergebnis |
|---|---|
| Build | Image 729 MB, alle drei App-Dienste aus einem Image |
| Erster Start bis `/health` ok (inkl. Modell-Download) | ~45 s |
| Erstindexierung 12 Berichte / 2 158 Seiten | **23,7 Min., 0 Fehler** |
| Kriterium 2: kleine PDF hineinkopiert → suchbar | **6 s**, richtige Seite |
| Kriterium 2: PDF gelöscht → aus dem Index | **~6 s** |
| Kriterium 5: Folgefrage auf Deutsch, dann API-Neustart → Verlauf noch da | ✅ |
| Kriterium 9: externer MCP-Client gegen den Container | ✅ beide Tools, Treffer mit Seite |
| Volumes gehören dem App-Benutzer, Container laufen nicht als root | ✅ |

### Beim Testen gefunden und behoben
1. **`API_KEY` kam leer im Container an** – in deiner `.env` stand die Zeile doppelt (die leere
   Vorlagenzeile weiter unten gewann). Von dir korrigiert.
2. **Folgeantwort „korrigierte“ grundlos die vorige Antwort.** Ursache: Die alte Antwort enthielt
   `[7]`, in der neuen Runde zeigte `[7]` aber auf eine ganz andere Textstelle. Claude hielt das
   für einen Fehler. Jetzt werden die `[n]`-Marker aus früheren Antworten entfernt, bevor Claude
   den Verlauf sieht (in der UI bleiben sie stehen). Dazu: Antworten erzählen nicht mehr, *wie*
   sie die Auszüge gelesen haben – deutlich knapper.

### Testen ohne Browser
[scripts/api_smoke.py](scripts/api_smoke.py) stellt Fragen über die API und zeigt den
Event-Strom mit Zeiten. Der API-Key wird dabei aus den Settings gelesen, nie angezeigt:
`docker compose exec -T api python - "Frage?" < scripts/api_smoke.py`

---

## Phase 7 – Docker: Dateien

### Gebaut
- [Dockerfile](Dockerfile): ein Image für Ingestor, MCP-Server und API; zweistufig (Bauen mit `uv`,
  schlankes Laufzeit-Image ohne Build-Werkzeuge), läuft als normaler Benutzer statt root
- [docker-compose.yml](docker-compose.yml): `qdrant`, `mcp-docs`, `ingestor`, `api` mit
  Healthchecks und Start-Reihenfolge
- [.dockerignore](.dockerignore): nur Code und Lockfile gehen ins Image – nie `.env`, PDFs, Caches

### Betrieb mit Docker (sobald Docker läuft)
Voraussetzung: `.env` enthält `ANTHROPIC_API_KEY` **und** `API_KEY` (beliebiges Passwort, das du
dann in der UI eingibst – ohne `API_KEY` bleibt die API absichtlich geschlossen).

- **Starten:** `docker compose up --build -d` → http://127.0.0.1:8000; Zustand mit `docker compose ps`
- **Erster Start dauert:** Modell-Download (1–3 Min.), danach indexiert der Ingestor alle 12 Berichte
  (~20–25 Min.). Fragen gehen schon währenddessen, finden aber nur bereits indexierte Berichte.
- **Fortschritt:** `docker compose logs -f ingestor`
- **Spätere Starts:** unter einer Minute, nichts wird neu indexiert
- **Stoppen:** `docker compose down` (Index, Gespräche, Modell bleiben erhalten)
- **Zurücksetzen:** `docker compose down -v` (löscht alles, nächster Start indexiert neu)

### Zum Verstehen
- **Start-Reihenfolge per Healthcheck:** `qdrant` muss gesund sein → `mcp-docs` startet, lädt das
  Modell und meldet sich gesund → erst dann starten `ingestor` und `api`. So lädt nur ein Dienst
  das Modell herunter, und die API findet beim Start sicher ihre Tools.
- **Volumes:** Benannte Docker-Speicher überleben `docker compose down`: `qdrant_data` (Index),
  `api_data` (Gespräche), `models_cache` (Modell). Nur `-v` löscht sie.
- **Umgebungsvariablen:** Deine `.env` gilt auch für die Container, aber Adressen wie
  `QDRANT_URL` werden in `docker-compose.yml` fest auf die Container-Namen gesetzt – so stört eine
  lokale `.env` mit `127.0.0.1` die Container nicht.

---

## Phase 5 – API ✅ (2026-12-15) – und damit auch Phase 6 gegen das echte Backend

### Gebaut
- [src/assistant/api/main.py](src/assistant/api/main.py): App-Aufbau – beim Start einmal
  MCP-Tools laden, Claude-Modelle, SQLite-Gedächtnis und Graph bauen
- [src/assistant/api/sse.py](src/assistant/api/sse.py): übersetzt Graph-Ereignisse in SSE-Events für die UI
- [src/assistant/api/routes.py](src/assistant/api/routes.py): `/api/chat`, `/api/threads/{id}`,
  `/api/documents`, `/health`
- [src/assistant/api/auth.py](src/assistant/api/auth.py): API-Key-Prüfung

### Selbst ausprobieren (ohne Docker)
Drei Terminals, jeweils im Projektordner:
```
# 1) Qdrant (Windows-Programm, Ulta-Bericht ist schon indexiert)
cd .cache; $env:QDRANT__STORAGE__STORAGE_PATH="qdrant-mcp-storage"; $env:QDRANT__SERVICE__HTTP_PORT="6340"; $env:QDRANT__SERVICE__GRPC_PORT="6341"; .\qdrant-bin-mcp\qdrant.exe
# 2) MCP-Server
$env:QDRANT_URL="http://127.0.0.1:6340"; $env:EMBEDDING_CACHE_DIR=".cache/models"; uv run python -m assistant.mcp_server
# 3) API + UI
$env:API_KEY="dev"; $env:MCP_DOCS_URL="http://127.0.0.1:8001/mcp"; $env:SQLITE_PATH=".cache/api-state/checkpoints.sqlite"; uv run uvicorn assistant.api.main:app --port 8000
```
Dann http://127.0.0.1:8000 öffnen, Key `dev`. (Mit Docker wird das später ein Befehl.)

### Geprüft
37 API-Tests (Gesamtsuite 217 grün). Manuell mit echtem Claude:

| Frage | Zeit bis erstes Wort | fertig | Ergebnis |
|---|---|---|---|
| *What were Ulta Beauty's net sales in Q4 fiscal 2022?* | 4,1 s | 6,2 s | $3,226.8 Mio., 8 Quellen, belegt |
| *Und wie hoch war der Nettogewinn in diesem Quartal?* | 5,2 s | 8,9 s | 340,8 Mio. US-$, auf Deutsch, belegt |

Verlauf übersteht einen API-Neustart; die echte UI im Browser zeigt Status, Antwort und Quellen.

### Zum Verstehen
- **Ablauf einer Frage in Sekunden:** Router 0,1 s → Recherche ab 1,4 s → Antwort ab 3,7 s,
  erstes Wort bei 4,1 s → Prüfer 4,7 s → fertig 6,2 s. Die Statuszeile in der UI zeigt genau
  diese Schritte live – dafür übersetzt `sse.py` die internen LangGraph-Ereignisse.
- **Warum nur Tokens vom Antwort-Knoten?** Auch Recherche und Prüfer erzeugen Text (Suchanfragen,
  Urteile). Der Nutzer soll aber nur die Antwort sehen – deshalb wird nach Knoten gefiltert.
- **Abbruch:** Schließt du den Browser mitten in der Antwort, merkt der Server das und stoppt den
  Graph – es werden keine weiteren (bezahlten) Claude-Aufrufe gemacht.
- **Sicher geschlossen:** Ist kein API-Key konfiguriert, ist die API zu (503) statt offen.

### Offener Punkt
Bricht man eine Anfrage ab, bleibt die Frage ohne Antwort im Verlauf stehen. Funktional harmlos,
aber unschön – Kandidat für den Feinschliff in Phase 9.

---

## Phase 2 – Ingestor ✅ (2026-12-15)

### Gebaut
- [src/assistant/ingest/pipeline.py](src/assistant/ingest/pipeline.py): eine Datei indexieren /
  entfernen, Abgleich Ordner ↔ Index
- [src/assistant/ingest/watcher.py](src/assistant/ingest/watcher.py): beobachtet den Ordner und
  arbeitet Änderungen nacheinander ab
- [src/assistant/ingest/__main__.py](src/assistant/ingest/__main__.py): `uv run python -m assistant.ingest [--once]`

### Geprüft
46 neue Tests (Gesamtsuite 179 grün). Manuell gegen ein echtes Qdrant:

| Aktion im Ordner | Ergebnis |
|---|---|
| Neustart, nichts geändert | Abgleich in 0,0 s, nichts neu indexiert (Hash gleich) |
| Best-Buy-10-Q hineinkopiert (30 Seiten) | nach **30 s** suchbar (10 s Erkennen + Warten, 20 s Indexieren) |
| Ulta-Bericht gelöscht | nach 4 s aus dem Index verschwunden |
| Datei in Unterordner verschoben | alter Eintrag weg, neuer als `sub/bb.pdf` da |
| Strg+Pause | „stoppe nach der aktuellen Datei“, sauber beendet |

### Zum Verstehen
- **Polling statt Events:** Normalerweise meldet das Betriebssystem „Datei geändert“. Über
  Docker-Bind-Mounts unter Windows kommen diese Meldungen nicht an – deshalb schaut der Watcher
  alle 5 s selbst nach (Polling). Etwas langsamer, dafür zuverlässig.
- **Entprellen:** Beim Kopieren eines großen PDFs sieht der Watcher die Datei schon, während sie
  noch wächst. Würde er sofort indexieren, läse er ein halbes PDF. Deshalb wartet er, bis Größe
  und Änderungszeit zweimal hintereinander gleich sind.
- **Hash statt Datum:** Ob eine Datei „neu“ ist, entscheidet ihr SHA-256-Fingerabdruck, nicht das
  Änderungsdatum. Kopiert man dieselbe Datei nochmal hinein, wird nichts neu berechnet.
- **Ein Arbeiter, eine Warteschlange:** Alle Änderungen landen in einer Schlange und werden
  nacheinander abgearbeitet – so schreiben nie zwei Vorgänge gleichzeitig dasselbe Dokument.
- **Lieber nichts als Falsches:** Ist die neue Fassung einer Datei kaputt, wird die alte aus dem
  Index entfernt. Sonst würde der Assistent aus einem Stand zitieren, den es so nicht mehr gibt.

### Abweichungen (SPEC §5.1, §12)
Entprell-Regel präzisiert, gesperrte/kaputte Dateien, fehlender Ordner, Exit-Codes.
Kleine Erweiterung in `store.py`: Fortschritts-Rückmeldung beim Einbetten großer Dateien.

---

## Erster echter Durchlauf: Claude + MCP + Graph ✅

Mit lokalem Qdrant (Ulta-Beauty-Bericht indexiert), MCP-Server und `scripts/ask.py`:

| Frage | Ergebnis |
|---|---|
| *What were Ulta Beauty's net sales in Q4 fiscal 2022?* | Englische Antwort: $3,226.8 Mio., +18,2 % ggü. Vorjahr, Belege S. 1/6/8 · `grounded=True` |
| *Und wie hoch war der Umsatz im gesamten Geschäftsjahr?* (Folgefrage, neuer Programmstart) | Deutsche Antwort: 10.208,6 Mio. US-$, +18,3 %, Beleg S. 1 · `grounded=True` |

**Gefundener und behobener Fehler:** Beim ersten Versuch kam auf eine englische Frage eine
deutsche Antwort. Ursache: Das Beispiel „German question → German answer“ im Antwort-Prompt
hat Claude in Richtung Deutsch gezogen. Der Prompt nennt jetzt beide Richtungen und wiederholt
die Regel am Ende ([prompts.py](src/assistant/graph/prompts.py)).

**Was man hier sieht:** Die Folgefrage „Und … im gesamten Geschäftsjahr?“ enthält weder Firma
noch Kennzahl. Der Recherche-Agent hat sie aus dem gespeicherten Verlauf (SQLite-Checkpointer)
zu einer vollständigen englischen Suchanfrage ergänzt – genau dafür ist er ein Agent und keine
feste Suche.

---

## Phase 3 – MCP-Server ✅ (2026-12-15)

### Gebaut
- [src/assistant/mcp_server/server.py](src/assistant/mcp_server/server.py): MCP-Server `mcp-docs`
  mit den Tools `search_documents` und `list_documents` plus `GET /health`
- [src/assistant/mcp_server/__main__.py](src/assistant/mcp_server/__main__.py): Start mit
  `uv run python -m assistant.mcp_server` (wartet auf Qdrant, wärmt das Modell auf)
- [scripts/mcp_smoke.py](scripts/mcp_smoke.py): externer Test-Client über HTTP

### Geprüft
22 MCP-Tests + alle Graph-Tests grün. Dazu ein Test, der echte MCP-Tool-Ergebnisse durch den
LangChain-Adapter in den Recherche-Knoten schickt – beweist, dass Phase 3 und Phase 4
zusammenpassen. Manuell gegen echtes Qdrant mit dem Ulta-Beauty-Bericht:

```
search_documents("Ulta Beauty net sales fourth quarter fiscal 2023", top_k=4): 4 Treffer
  0.831  ULTABEAUTY_2023Q4_EARNINGS.pdf, Seite 1: … Net Sales of $3.2 Billion …
  0.717  ULTABEAUTY_2023Q4_EARNINGS.pdf, Seite 6: Consolidated Statements of Income …
GET /health -> 200 {"status":"ok","qdrant":"ok","collection":"company_docs"}
```

### Zum Verstehen
- **Was ein MCP-Server konkret anbietet:** Für jedes Tool Name, Beschreibung und JSON-Schema
  der Parameter (z. B. `top_k` zwischen 1 und 20). Claude liest genau diese Beschreibung und
  entscheidet daraus, wann und wie es das Tool aufruft – deshalb steht darin, dass der Korpus
  aus englischen Finanzberichten besteht und Anfragen Firma, Kennzahl und Zeitraum nennen sollen.
- **Zwei Antwortformen:** Das Tool liefert die Treffer einmal als Text (das liest Claude) und
  einmal als strukturierte Daten (die liest unser Code, um Quellen und Seiten sauber zu übernehmen).
- **Zustandslos:** Jeder Tool-Aufruf ist unabhängig, der Server merkt sich nichts zwischen
  Aufrufen. Das macht ihn einfach und beliebig neu startbar.
- **Wiederverwendbar:** Derselbe Server ließe sich in Claude Desktop oder Claude Code eintragen –
  dann könntest du dort direkt in den Finanzberichten suchen.

### Abweichungen (SPEC §6, §12)
Rückgabeformat, zustandsloses HTTP und `/health` festgelegt. Unter Windows lokal immer
`127.0.0.1` statt `localhost` verwenden (sonst ~2 s Verzögerung pro Anfrage).

---

## Phase 4 – Agenten-Graph ✅ (mit Fakes; echter Test folgt nach Phase 3)

### Gebaut
- [src/assistant/graph/state.py](src/assistant/graph/state.py): gemeinsamer Zustand aller Knoten
- [src/assistant/graph/prompts.py](src/assistant/graph/prompts.py): alle Anweisungen an Claude
- [src/assistant/graph/nodes/](src/assistant/graph/nodes/): `router`, `research`, `answer`, `grader`
- [src/assistant/graph/builder.py](src/assistant/graph/builder.py): `build_graph(model, fast_model, tools, checkpointer)`
- [scripts/ask.py](scripts/ask.py): eine Frage im Terminal stellen (sobald MCP-Server + Key da sind)

### Geprüft
43 Graph-Tests mit nachgebauten („Fake“-)Modellen, die vorgegebene Antworten liefern. Alle vier
Wege sind abgedeckt: direkt · Recherche ok · eine Wiederholung · zwei Ablehnungen → Abbruch
mit `grounded=false`. Dazu: Tool-Limit 3, Duplikate, Gedächtnis über mehrere Turns, Speichern in SQLite.

### Zum Verstehen
- **Wie der Graph Folgefragen versteht:** Der Checkpointer speichert pro Gespräch (`thread_id`)
  die Nachrichten. Bei „Und 2021?“ sieht der Recherche-Agent den Verlauf und macht daraus eine
  vollständige englische Suchanfrage („AMD revenue 2021“).
- **Was ins Gedächtnis kommt – und was nicht:** Nur die finale Antwort. Verworfene Entwürfe und
  die Suchergebnisse bleiben draußen, sonst würde das Gespräch mit jeder Frage länger und teurer
  und Claude würde von alten, abgelehnten Entwürfen beeinflusst.
- **Testen ohne echtes LLM:** Das Fake-Modell bekommt ein Drehbuch („antworte zuerst mit
  Tool-Aufruf X, dann mit Text Y“) und protokolliert, was es gefragt wurde. So prüfen wir
  die *Logik* des Graphen – ob Claude *gut* antwortet, misst später das Eval.
- **Structured Output:** Router und Prüfer müssen maschinenlesbar antworten
  (`{"route": "research"}`, `{"grounded": false, ...}`). Claude bekommt dafür ein JSON-Schema
  vorgegeben und hält sich garantiert daran.
- **Sicherheitsnetz:** Hat der Router „Recherche“ entschieden, *muss* gesucht werden. Sucht
  Claude trotzdem nicht, wird es einmal ermahnt; hilft das nicht, sucht der Knoten selbst.

### Abweichungen (SPEC §4.3, §4.4, §12)
Neues State-Feld `grounded`; Quellen hängen an der finalen Antwort (für die Verlaufsansicht);
Structured Output per JSON-Schema; erzwungene Mindestsuche.

---

## Phase 6 – Chat-UI ✅ (gegen Mock-Server; echter Test folgt mit Phase 5)

### Gebaut
- [src/assistant/api/static/index.html](src/assistant/api/static/index.html): eine Datei, reines
  HTML/CSS/JS, kein Build, keine externen Quellen. Verlauf, Statuszeile, gestreamte Antwort,
  `[n]`-Belege klickbar → springt zur Quelle, Hinweis bei unbelegter Antwort, Dokumentliste,
  Stop-Knopf, Hell/Dunkel, funktioniert ab 375 px Breite.
- [scripts/mock_sse_server.py](scripts/mock_sse_server.py): Schein-Backend mit fertigen Antworten.

### Selbst ausprobieren
`uv run python scripts/mock_sse_server.py` → http://127.0.0.1:8000 → Key `dev`.
Normale Frage = Recherche-Weg mit `retry`; „hallo“ = direkter Weg; „fehler“ = Fehlerfall.

### Geprüft
Headless Chrome: 34/34 Prüfschritte (Key-Abfrage, Streaming, Retry, Quellen, Neuladen,
Neues Gespräch, Stop, Fehler, Mobil-Layout). Der SSE-Parser wurde mit >300 zufälligen
Zerstückelungen des Streams getestet – jedes Mal identisches Ergebnis.

### Zum Verstehen
- **Warum nicht `EventSource`?** Der Browser-Standard für SSE kann nur GET und keine eigenen
  Header – wir brauchen POST (Frage im Body) und `X-API-Key`. Deshalb liest die Seite den
  Antwort-Stream selbst Stück für Stück (`fetch` + `ReadableStream`) und zerlegt ihn in Events.
- **Warum ist das knifflig?** Netzwerk-Pakete halten sich nicht an Event-Grenzen: Ein Event
  kann mitten im Wort, mitten in einem Umlaut (UTF-8-Bytes) oder zwischen `\r` und `\n`
  zerschnitten ankommen. Der Parser puffert, bis ein Event vollständig ist.
- **Sicherheit:** Modellantworten und Dokumenttexte gelten als nicht vertrauenswürdig. Sie werden
  nie als HTML eingefügt, sondern immer als reiner Text – ein `<script>` in einem PDF kann so
  nichts ausrichten. Zusätzlich verbietet eine Content-Security-Policy fremde Quellen.

### Abweichungen (SPEC §7.1, §12)
Client erzeugt die `thread_id`; Antwortformate für Thread-Verlauf und Dokumentliste festgelegt.

---

## Phase 1 – RAG-Kern ✅ (2026-12-15)

### Gebaut
- [scripts/fetch_financebench.py](scripts/fetch_financebench.py): lädt Datensatz, wählt die 12
  Berichte mit den meisten Fragen → **12 PDFs, 2 158 Seiten, 52 Fragen**
  (`data/docs/`, `eval/financebench_questions.jsonl`, beides nicht im Repo).
- [src/assistant/rag/pdf.py](src/assistant/rag/pdf.py): Text pro Seite aus PDFs
- [src/assistant/rag/chunking.py](src/assistant/rag/chunking.py): Abschnitte à ~1000 Zeichen, nie über Seitengrenzen
- [src/assistant/rag/store.py](src/assistant/rag/store.py): alles rund um Qdrant – anlegen,
  einfügen, löschen, suchen, auflisten
- [scripts/try_search.py](scripts/try_search.py): Suche mit dem echten Modell ausprobieren

### Geprüft
68 Tests grün (offline). Manuell mit echtem `bge-base` am AMD-10-K (121 Seiten):

| | Wert |
|---|---|
| Modell-Download (einmalig) | 24 s, 209 MB |
| Text extrahieren | 14 s → 520 Chunks |
| Einbetten + Speichern | 74 s (~0,15 s pro Chunk) |
| Eine Suche | 30–45 ms |
| Treffer der Belegseite in Top 5 | **4 von 7 Fragen** |

### Zum Verstehen
- **Was im Speicher liegt:** Pro Chunk ein Vektor (768 Zahlen) plus „Payload“: Datei, Seite,
  Text, Hash. Gesucht wird über den Vektor, angezeigt wird die Payload.
- **Deterministische IDs:** Die ID eines Chunks wird aus `Datei:Nummer` berechnet. Indexiert man
  dieselbe Datei nochmal, überschreibt sie sich selbst statt Duplikate zu erzeugen.
- **Warum 3 von 7 Fragen danebengingen:** Die Fehlschläge sind fast alle Fragen zu Tabellen
  (z. B. Umsatz nach Segment). `pypdf` macht aus Tabellen Fließtext ohne Spaltenstruktur – die
  Zahlen verlieren ihren Zusammenhang, der Vektor passt schlecht zur Frage. Das Eval in Phase 8
  wird zeigen, wie groß das Problem insgesamt ist. Mögliche Verbesserungen: Recherche-Agent
  sucht mehrfach mit anderen Formulierungen (macht er schon), Hybrid-Suche, bessere
  Tabellenextraktion.
- **Seitennummern:** Der Datensatz zählt ab 0, wir ab 1 – an allen 64 Belegen überprüft.

### Abweichungen (SPEC §12)
- Erste Indexierung aller 12 Berichte dauert auf der CPU **~20–25 Minuten** (nur einmal; danach
  im Volume gespeichert). Akzeptanzkriterium „< 30 s“ gilt nur noch für kleine PDFs.
- Auswahl enthält auch zwei Quartalsberichte (10-Q) und eine Earnings-Mitteilung.
- fastembed lädt eine optimierte ONNX-Fassung von `bge-base` (gleiche Vektoren, schneller).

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
