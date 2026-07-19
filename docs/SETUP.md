# Setup

Schritt-für-Schritt-Installation. Vom Klon bis zur ersten Antwort im
Browser.

---

## Voraussetzungen

- **Ein OpenAI-API-Key** (`OPENAI_API_KEY`) — LLM und Embeddings laufen
  über die OpenAI-API.
- **`brew`** für die Tooling-Installation. Läuft plattformunabhängig
  (macOS/Linux); kein Apple-Silicon-Zwang mehr, da kein lokales
  Modell-Inferencing mehr stattfindet.
- **ChromaDB-Index** pro Manifesto ~50 MB Disk.

---

## 1. Tooling installieren

```bash
brew install uv git
```

`uv` verwaltet die Python-Env aus `pyproject.toml`.

---

## 2. Repo klonen + Python-Env aufbauen

```bash
git clone git@github.com:jannisg0/klartext.git
cd klartext
uv sync                  # erstellt .venv, installiert openai, ChromaDB, FastAPI etc.
uv run pre-commit install
```

`uv sync` zieht `openai`, ChromaDB, FastAPI, ragas + alle Test-Deps in
~1 min.

---

## 3. Environment-Konfiguration

```bash
cp .env.example .env
```

**`OPENAI_API_KEY` in `.env` eintragen** — ohne Key schlägt jeder
LLM-/Embedding-Call fehl. Wichtigste weitere Knobs (komplette Liste in
`.env.example`):

| Variable | Default | Zweck |
|----------|---------|-------|
| `OPENAI_BASE_URL` | leer (`api.openai.com`) | Alternativer Endpunkt (Azure/Proxy) |
| `OPENAI_MODEL_MAIN` | `gpt-4o-mini` | Antwort-Generierung |
| `OPENAI_MODEL_HELPER` | `gpt-4o-mini` | Enrichment + Query-Expansion |
| `OPENAI_MODEL_RERANK` | `gpt-4o-mini` | Log-Prob-Reranking (braucht logprobs-Support) |
| `EMBEDDING_MODEL` | `text-embedding-3-small` | Dense-Vektoren |
| `RERANK_CANDIDATE_POOL` | `12` | Wie viele Hits der Reranker scort (1 API-Call je Hit) |
| `RERANK_TOP_K` | `5` | Chunks im LLM-Prompt |
| `RERANK_SCORE_THRESHOLD` | `0.3` | Mindestrelevanz (0..1) |
| `QUERY_EXPANSION_ENABLED` | `true` | Alt-Formulierungen via Helper-LLM |
| `CONTEXTUAL_ENRICHMENT_ENABLED` | `true` | 1 Kontext-Satz pro Chunk beim Ingest |
| `CORS_ORIGIN` | `http://localhost:5173` | Vite-Dev-Server |

---

## 5. Daten einlesen

Wahlprogramme als PDFs in `data/manifestos/<party>.pdf` ablegen:

```
data/manifestos/
  spd.pdf
  cdu.pdf
  diegrünen.pdf
  dielinke.pdf
  fdp.pdf
  afd.pdf
```

Der Dateiname (lowercased) wird zum `party`-Slug; `spd.pdf` → Chunks
`spd_p1_c0`, `spd_p1_c1`, …

Optional: Tweets in `data/tweets/<politician>.json` (Format siehe
`data/tweets/_example.json`). Für Persona-Modus relevant.

Optional: Eval-Goldset in `data/eval/goldset.json` (Format siehe
`_example.json`) — Session G.

```bash
uv run python -m scripts.ingest
```

Erster Lauf:

- Embeddings + Enrichment laufen als OpenAI-API-Calls, kein
  Modell-Download.
- Pro Chunk ein Helper-LLM-Call für Enrichment (bei 63 Chunks ~2-3 min,
  abhängig von der API-Latenz).
- Schreibt `chromadb/chroma.sqlite3`, `chromadb/bm25_index.pkl`,
  `chromadb/enrichment_cache.json`.

Folgeläufe nutzen den Cache → neue Chunks dauern ~1 s, bekannte
sofort.

---

## 6. Backend starten

```bash
uv run uvicorn backend.main:app --host 127.0.0.1 --port 8001 --reload
```

Health-Check:

```bash
curl -s http://127.0.0.1:8001/health
# {"status":"ok","llm":true,"chromadb":true,"bm25":true,"chunks":62}
```

Smoke-Test:

```bash
curl -N -s -X POST http://127.0.0.1:8001/chat \
  -H "Content-Type: application/json" \
  -d '{"query":"Was sagt die SPD zur Bildungspolitik?","party_filter":["spd"]}' \
  --max-time 60
```

Erwartete Reihenfolge: `sources` → `token`+ → `citations` → `done`.

---

## 7. Frontend starten

```bash
cd frontend
npm install
npm run dev        # bindet :5173 (strict)
```

`http://localhost:5173/` im Browser. Erste Frage stellen, Sources-
Panel rechts füllt sich, Tokens streamen, Citations als Pillen unter
der Antwort. Detail siehe [`FRONTEND.md`](FRONTEND.md).

---

## 8. Tests + Linting

```bash
uv run pytest -q              # 112 grün
uv run ruff check
uv run ruff format --check
```

Frontend:

```bash
cd frontend && npm run lint && npm run build
```

---

## Häufige Stolpersteine

Siehe [`TROUBLESHOOTING.md`](TROUBLESHOOTING.md).
