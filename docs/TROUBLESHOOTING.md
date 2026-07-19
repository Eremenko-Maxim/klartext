# Troubleshooting

Bekannte Probleme aus der Entwicklung + ihre Lösungen. Wenn dir
etwas hier nicht hilft: `tail -f logs/klartext.log` und den
Backend-Stacktrace anschauen (`uv run uvicorn ... --log-level
debug`).

---

## `openai.AuthenticationError: Incorrect API key provided`

**Symptom:** `/chat` liefert 500, Backend-Log zeigt
`AuthenticationError` beim ersten LLM- oder Embedding-Call.

**Ursache:** `OPENAI_API_KEY` fehlt in `.env` oder ist leer —
`backend/config.py` defaultet bewusst auf `""`, damit der Key nie im
Code steht.

**Fix:** `cp .env.example .env` (falls noch nicht geschehen), Key aus
dem OpenAI-Dashboard eintragen, Backend neu starten. Health-Check
prüft das vorab: `curl /health | jq .llm` → `false` heißt Key fehlt
oder ist ungültig.

---

## `openai.RateLimitError` / `/chat` bricht mitten im Stream ab

**Symptom:** Erste Tokens kommen, dann Fehler im Log, Stream endet
ohne `done`-Event.

**Ursache:** Der Reranker macht bis zu `RERANK_CANDIDATE_POOL`
API-Calls **pro Query** (Default 12), zusätzlich Query-Expansion +
Enrichment beim Ingest. Bei niedrigem Tier-Limit reicht das für ein
Rate-Limit.

**Fix:** `RERANK_CANDIDATE_POOL` in `.env` senken (z. B. auf 6–8),
oder `QUERY_EXPANSION_ENABLED=false` setzen. Für den Ingest: Backoff
ist nicht eingebaut — bei großen PDF-Mengen ggf. in Batches
ingestieren.

---

## Frontend zeigt "keine belastbaren Stellen", obwohl curl Tokens liefert

**Symptom:** `curl POST /chat` produziert 300+ `event: token` Frames,
aber das React-Frontend zeigt sofort `BelowThresholdState`.

**Ursache:** `sse-starlette` emittiert SSE-Frames mit `\r\n` Line-
Endings und `\r\n\r\n` Event-Trenner. Ein naiver Parser, der nur
`\n\n` sucht, findet niemals das Event-Ende. Buffer wächst, keine
Frames werden an den Reducer dispatcht, `status` flippt direkt auf
`done` mit `tokens.length === 0`.

**Fix:** Im Code bereits gefixt — siehe
`frontend/src/api/chatStream.js`:

```js
buffer += decoder.decode(value, { stream: true }).replace(/\r\n/g, '\n')
```

Wenn nach `git pull` noch nicht da: Vite Hot-Reload, dann
`Cmd+Shift+R` im Browser.

---

## LLM ignoriert Citation-Format / keine Pillen in der Antwort

**Symptom:** `citations`-Event kommt mit `verified: []` und
`unverified: []`. Antwort hat keine `[PARTEI – Seite X]`-Stellen.

**Ursache:** Kleine/günstige Modelle (z. B. `gpt-4o-mini` ohne
Few-Shot) ignorieren abstrakte Format-Regeln.

**Fix:** Im Code bereits gefixt — `backend/prompt_builder.py`
enthält Few-Shot-Beispiele + dynamische Citation-Whitelist
(`build_citation_whitelist(hits)`). Wenn nach `git pull`
die Citations immer noch fehlen: Backend neu starten, dass die
neue System-Prompt-Version geladen wird.

---

## "Modell zitiert nur Seiten 2/3/12" obwohl Sources andere Seiten zeigen

**Symptom:** Sources im Frontend zeigen z. B. Seiten 5, 7, 21.
Antwort zitiert aber `[SPD – Seite 2]` und `[SPD – Seite 12]`, die
nicht in den Sources sind → alle als `unverified` markiert.

**Ursache:** Kleine LLMs **kopieren** Page-Nummern aus den Few-
Shot-Beispielen literally — besonders wenn die Frage thematisch
ähnlich zum Beispiel ist.

**Fix:** Dynamisch generierte Whitelist im System-Prompt
(`build_citation_whitelist`) listet exakt die zulässigen Citations
für genau diese Anfrage. Bereits eingebaut. Wenn das Symptom auf
deinem System auftritt: Code-Stand prüfen
(`git log backend/prompt_builder.py | head`).

---

## `chromadb.errors.InvalidDimensionException` nach Modell-/Embedding-Wechsel

**Symptom:** `collection.query()` oder `.add()` wirft einen
Dimension-Mismatch, obwohl der Ingest vorher lief.

**Ursache:** ChromaDB-Collections sind auf die Dimension des
Embeddings festgenagelt, mit dem sie befüllt wurden. Ein Wechsel von
`EMBEDDING_MODEL` (z. B. `text-embedding-3-small` → `-large`) oder ein
Ändern von `EMBEDDING_DIMENSIONS` erzeugt einen anderen Vektorraum —
alte und neue Vektoren sind inkompatibel.

**Fix:** Nach jedem Embedding-Modell-/Dimensions-Wechsel:
ChromaDB-Collections leeren (`chromadb/`-Inhalt + `bm25_index.pkl`
löschen) und `uv run python scripts/ingest.py` neu laufen lassen.
Der `enrichment_cache.json` darf bleiben (content-basierter Cache,
unabhängig vom Embedding-Modell).

---


## "Port 5173 / 8001 is already in use"

**Symptom:** Vite oder Uvicorn schmeißt bei Start einen Bind-Error.

**Ursache:** Ein Zombie-Prozess hält noch den Port (oft eine alte
Background-Session).

**Fix:**
```bash
lsof -nP -iTCP:5173 -sTCP:LISTEN     # Vite Frontend
lsof -nP -iTCP:8001 -sTCP:LISTEN     # FastAPI Backend
kill <PID>
```

---

## "Dazu finden sich keine belastbaren Stellen" bei jeder Frage

**Symptom:** Egal welche Frage, Frontend antwortet immer mit
`BelowThresholdState`.

**Ursachen-Checklist:**
1. **Ingest gelaufen?** `curl /health | jq .chunks` — wenn 0, dann
   `uv run python -m scripts.ingest` ausführen.
2. **OpenAI-API erreichbar / Key gültig?** Log-Prob-Reranker schlägt
   lautlos fehl wenn der Call fehlschlägt → alle Scores 0.0 →
   `below_threshold`. `curl /health | jq .llm` prüfen; Backend-Log auf
   `AuthenticationError`/`RateLimitError` durchsuchen.
3. **Ja/Nein-Tokenset veraltet?** `_JA_TOKENS`/`_NEIN_TOKENS` in
   `backend/reranker.py` matchen ggf. nicht die Top-Logprob-Tokens des
   aktuell konfigurierten Modells → Score 0.0 für alle Chunks.
   Backend-Log zeigt `chat.empty_context below_threshold=True`.
4. **Threshold zu strikt?** `RERANK_SCORE_THRESHOLD` in `.env`
   senken (Default `0.3`).
5. **Party-Filter zu eng?** Wenn nur SPD ingestet ist und User filtert
   auf CDU → no hits. Auf "alle" stellen oder weitere PDFs ingesten.
6. **SSE-Parser-Bug** (siehe oben) — wenn curl Tokens zeigt aber
   Frontend nicht, ist es CRLF.

---

## Tests grün, Frontend-Build grün, aber `/chat` antwortet 500

**Symptom:** Uvicorn-Log zeigt `Internal Server Error`,
`backend.main` Stacktrace.

**Fix:** `uv run uvicorn ... --log-level debug` für vollständigen
Trace. Häufige Auslöser:
- ChromaDB-Collection leer (siehe oben Ingest).
- `OPENAI_API_KEY` fehlt oder ungültig (siehe oben).
- OpenAI-API nicht erreichbar (Netzwerk / `OPENAI_BASE_URL` falsch
  konfiguriert, falls gesetzt).
