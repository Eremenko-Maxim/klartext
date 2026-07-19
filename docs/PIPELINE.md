# Pipeline-Details

Quelle der Architektur-Übersicht: [`ARCHITECTURE.md`](ARCHITECTURE.md).
Hier: jede Stufe im Detail mit Default-Werten und Implementierungs-
Verweisen.

---

## Ingestion

**CLI:** `uv run python -m scripts.ingest`
**Input:** PDFs in `data/manifestos/<party>.pdf`, JSON-Tweets in
`data/tweets/<politician>.json` (außer `_example.json`).
**Output:** `chromadb/chroma.sqlite3` + `chromadb/bm25_index.pkl` +
`chromadb/enrichment_cache.json`.

### 1. PDF-Parsing — `backend/pdf_parser.py`

PyMuPDF liefert eine TextBlock-Liste mit `(text, fontsize, page,
bbox)`. `detect_heading_sizes()` ermittelt die drei häufigsten
Fontsizes als H1/H2/H3 — eine kleine `tolerance`-Bucket dämpft
Anti-Aliasing-Rauschen. `classify_blocks()` taggt jeden Block mit
`heading_level ∈ {0,1,2,3}`.

### 2. Chunking — `backend/chunker.py`

`chunk_document(blocks, chunk_size=500, overlap=100,
tokenize=None)`:
- Baut hierarchische `section_path`-Strings ("Wirtschaft >
  Steuerpolitik > Vermögensteuer").
- Splittet Body-Text in `chunk_size`-Token-Fenster mit
  `overlap` Token Überlapp.
- **Bricht niemals über Section-Grenzen.**
- Pro Seite eigener `chunk_idx`-Counter → idempotente IDs
  `{party}_p{page}_c{idx}`.

Tokenizer wird injiziert (Default Whitespace-Split; Produktion
nutzt `tiktoken`).

### 3. Contextual Enrichment — `backend/enricher.py`

Anthropic-Methode: pro Chunk ein Satz vom Helper-LLM, der erklärt
wo der Chunk im Programm sitzt. Wird vor den Chunk-Text geklebt
und mit eingebettet.

Cache-Key: `SHA256(section_path + text)` → JSON-Datei.
**Content-basiert**, also überlebt Modell-Wechsel: wer den Helper
austauscht, behält bestehende Enrichments. Nur neue Chunks
bekommen Sätze vom neuen Modell.

Toggle: `CONTEXTUAL_ENRICHMENT_ENABLED=true|false`.

### 4. Embedding — OpenAI Embeddings-API

`text-embedding-3-small` (default, 1536-dim) via
`client.embeddings.create()`, gebatcht (~256 Texte pro Call). Liefert
dense Vektoren für ChromaDB. `EMBEDDING_DIMENSIONS` pinnt optional eine
kleinere Dimension (API-seitiges Truncation). Sparse-Retrieval nutzt
BM25 statt eines Sparse-Embedding-Outputs.

### 5. BM25-Persistenz — `backend/bm25_index.py`

`Bm25Index.build({chunk_id: text})` baut `rank_bm25.BM25Okapi` mit
Unicode-aware `\w+`-Tokenizer (lowercase). `save()`/`load()` als
Pickle.

### 6. ChromaDB-Write

Collection: `klartext_manifestos`. Metadaten pro Chunk:
`{party, section_path, page, chunk_id, context, source_pdf}`.

Tweets analog ohne Chunking → Collection `klartext_tweets`.

---

## Runtime

**Endpoint:** `POST /chat` (siehe [`API.md`](API.md)).
**Orchestrator:** `backend/main.py:_stream_chat` (async-Generator).

### 1. Query Expansion (optional) — `backend/retriever.py:expand_query`

Helper-LLM-Call (`OPENAI_MODEL_HELPER`, default `gpt-4o-mini`) für 2
Alt-Formulierungen. Toggle: `QUERY_EXPANSION_ENABLED`, default `true`.
Kostet einen zusätzlichen API-Call pro Query.

### 2. Hybrid Retrieval — `backend/retriever.py:HybridRetriever.retrieve`

Pro Query:
- **Dense**: `embedder.embed([query])` (OpenAI-API) →
  `collection.query(top_k=30, where={'party': {'$in': party_filter}})`.
- **Sparse**: `bm25.search(query, top_k=30)`, post-Filter über
  ID-Prefix (`spd_*`, `cdu_*`, …) für party-Filter.

Defaults: `RETRIEVAL_TOP_K_DENSE=30`, `RETRIEVAL_TOP_K_SPARSE=30`.

### 3. RRF-Fusion — `backend/retriever.py:rrf_fuse`

Reciprocal Rank Fusion mit `k=60`:
`score(id) = Σ 1 / (60 + rank_in_list)`.
Pool aller Listen, sortiert absteigend nach Score, top 30 keepen.

### 4. Log-Prob Reranking — `backend/reranker.py`

Kein separates Reranker-Modell. Nutzt dieselbe OpenAI-API
(`OPENAI_MODEL_RERANK`, default `gpt-4o-mini`).

Vor dem Rerank kappt `_stream_chat` den RRF-Pool auf
`RERANK_CANDIDATE_POOL` (default 12) — jeder Hit im Pool kostet einen
eigenen API-Call, das begrenzt Kosten und Latenz.

`LogProbReranker.rerank(query, hits, top_k=5)`:
- Pro Hit: LLM-Call mit `max_tokens=1`, `logprobs=True`,
  `top_logprobs=5`. Frage: „Ist dieser Text relevant für die Frage?
  Antworte nur Ja oder Nein."
- Score = `P(Ja) / (P(Ja) + P(Nein))` — normalisiert über Ja/Nein-Masse,
  damit unrelated Tokens in den Top-Logprobs den Score nicht
  verwässern.
- Drop Hits mit Score < `RERANK_SCORE_THRESHOLD` (default `0.3`).
- Wenn Top-Hit < Threshold → `below_threshold=True` Signal.

### 5. Prompt-Konstruktion — `backend/prompt_builder.py`

`build_neutral_prompt(query, hits, history?)` →
`list[Message]`. Inhalt:
- Hartes Citation-Regelwerk (siehe `_NEUTRAL_SYSTEM`).
- **Citation Whitelist** (`build_citation_whitelist(hits)`): genau
  die `[PARTEI – Seite N]`-Strings der retrieved Hits, eingebaut in
  den System-Prompt. Verhindert dass das Modell Page-Nummern aus
  Few-Shot-Beispielen halluziniert.
- Few-Shot-Beispiele im Mindestlohn- / Vermögensteuer-Stil.
- Retrieved Chunks als Block.

Persona-Variante: zusätzlicher Overlay mit Tweets als Tonal-Reference
+ Pflicht-Footer `[Stil-Imitation – keine echten Zitate]`.

Conversation-History wird auf `MAX_HISTORY=10` Messages gekappt.

### 6. LLM-Streaming — `backend/llm.py`

`OpenAILLM.chat_stream(messages)`:
- OpenAI SDK gegen `api.openai.com` (Default) oder gegen
  `OPENAI_BASE_URL`, falls gesetzt (Azure/Proxy).
- Yielded werden nur nicht-leere `delta.content`-Strings.

### 7. Citation Verification — `backend/citation_verifier.py`

Nach `done` (Server-side, vor `citations`-Event):
- Regex `\[(\w+)\s*[–—-]\s*Seite\s+(\d+)\]` extrahiert alle
  Citations aus der Antwort.
- Vergleich gegen `{(party.lower(), page): hit}` aus retrieved Hits.
- Dedupliziert.
- Ausgabe: `VerificationResult(verified=[...], unverified=[...])`.

### 8. SSE-Stream-Reihenfolge

```
event: sources       data: [SourceItem, ...]
event: token         data: {"text": "..."}  (n mal)
event: citations     data: {"verified": [...], "unverified": [...]}
event: done          data: {}
```

Bei `below_threshold`: `sources` (möglicherweise leer) →
`citations` (leer) → `done`. **Keine** token-Events.

Bei Backend-Fehler: einzelnes `error`-Event mit `{message}`.

Frontend-SSE-Contract identisch in
[`API.md`](API.md) + [`FRONTEND.md`](FRONTEND.md).
