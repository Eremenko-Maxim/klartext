# Architektur

Klartext ist eine **Retrieval-Augmented-Generation-Pipeline** für deutsche
Wahlprogramme. LLM und Embeddings laufen über die OpenAI-API; Retrieval,
Vektor-DB und BM25-Index bleiben lokal. Antworten tragen ihre
Quellenangaben mit, jede Aussage wird gegen die retrieved Chunks
verifiziert.

---

## Pipeline auf einen Blick

```
                  ┌─────────────────────────────────────────────────────────┐
INGESTION         │                                                         │
(einmalig)        │  PDFs  ──►  Parser   ──►  Chunker   ──►  Enricher       │
                  │  📄        (PyMuPDF)     (500 tok,       (Helper-LLM:   │
                  │                          overlap=100,    1 Satz pro     │
                  │                          section-aware)  Chunk, SHA256- │
                  │                                          cache)         │
                  │                              │                          │
                  │                              ▼                          │
                  │                    Embedder (OpenAI-API)                │
                  │                              │                          │
                  │                              ▼                          │
                  │           ┌──────────────────┴───────────────────┐      │
                  │           ▼                                      ▼      │
                  │      ChromaDB                              BM25-Index   │
                  │   (dense vectors)                      (rank_bm25.pkl)  │
                  └─────────────────────────────────────────────────────────┘

                  ┌─────────────────────────────────────────────────────────┐
RUNTIME           │  User-Query                                             │
(pro Frage)       │     │                                                   │
                  │     ▼                                                   │
                  │  Query Expansion (optional, off by default)             │
                  │     │                                                   │
                  │     ▼                                                   │
                  │  Hybrid Retrieval:  Dense (OpenAI-Embed + Chroma) ◄──┐  │
                  │                     Sparse (BM25)              │       │
                  │     │                                          │       │
                  │     ▼                                          │       │
                  │  RRF-Fusion  ──►  Log-Prob Rerank (Ja/Nein)  ──►  Top-K │
                  │                                                │       │
                  │     ┌──────────────────────────────────────────┘       │
                  │     ▼                                                  │
                  │  Prompt-Builder (Neutral / Persona) + Citation-        │
                  │                  Whitelist + Few-Shot                  │
                  │     │                                                  │
                  │     ▼                                                  │
                  │  OpenAILLM-Streaming (gpt-4o-mini via OpenAI-API)      │
                  │     │                                                  │
                  │     ▼                                                  │
                  │  Citation Verifier (post-hoc Regex-Check)              │
                  │     │                                                  │
                  │     ▼                                                  │
                  │  SSE-Stream:  sources → token+ → citations → done      │
                  └────────────────────────────────────────────────────────┘
```

---

## Module-Map

| Modul | Pfad | Aufgabe |
|-------|------|---------|
| **PDF-Parser** | `backend/pdf_parser.py` | PyMuPDF, Heading-Detection (Top-3 Fontsizes) |
| **Chunker** | `backend/chunker.py` | Section-aware Chunking, 500 tokens, overlap 100 |
| **Enricher** | `backend/enricher.py` | Contextual Enrichment via Helper-LLM, SHA256-Cache |
| **BM25-Index** | `backend/bm25_index.py` | Sparse-Index, Pickle-Persistenz |
| **Retriever** | `backend/retriever.py` | Hybrid Retrieval (dense + sparse + RRF), party-Filter, Query-Expansion |
| **Reranker** | `backend/reranker.py` | Log-Prob Reranker (Ja/Nein via LLM), Threshold-Cutoff, leeres-Ergebnis-Signal |
| **Prompt-Builder** | `backend/prompt_builder.py` | Neutral + Persona, Citation-Whitelist + Few-Shot |
| **LLM** | `backend/llm.py` | `OpenAILLM` (OpenAI Chat Completions), Streaming-Chat |
| **Citation-Verifier** | `backend/citation_verifier.py` | Regex-Extraction + Verify gegen retrieved Hits |
| **Config** | `backend/config.py` | Pydantic-Settings, alle Knobs aus `.env` |
| **API** | `backend/main.py` | FastAPI-App, SSE-`/chat`, Health-Probe, Threadpool-Wrap |

Ingestion-CLI: `scripts/ingest.py`. Eval-CLI: `scripts/eval.py` (Session G, noch Skelett).

---

## Daten- und Kontrollfluss (Runtime)

1. **User stellt Frage** → `POST /chat` mit `ChatRequest`
   (`query`, `party_filter?`, `politician?`, `history[]`).
2. **`backend/main.py:_stream_chat`** läuft als async-Generator.
   Jeder synchrone Modell-Call wird via `starlette.concurrency.
   run_in_threadpool` ausgelagert, damit der Event-Loop frei bleibt
   und `/health` während Inferenz antwortbereit ist.
3. **Query Expansion** ist standardmäßig an (`QUERY_EXPANSION_
   ENABLED=true`). Wenn an: Helper-LLM generiert 2 Alt-Formulierungen.
4. **Retrieval**: für jede Query embed via OpenAI-API, query ChromaDB
   (`top_k=30`) + BM25 (`top_k=30`), Filter auf `party_filter`.
5. **RRF-Fusion** poolt alle Listen, Score `1/(60+rank)`, top 30. Der
   Kandidaten-Pool fürs Reranking wird danach auf
   `RERANK_CANDIDATE_POOL` (default 12) gekappt — jeder Hit kostet
   einen API-Call.
6. **Reranker** scort `(query, chunk)`-Paare per Log-Prob-Ja/Nein-Frage
   gegen dieselbe OpenAI-API und filtert nach Threshold
   (`RERANK_SCORE_THRESHOLD=0.3`). Top `RERANK_TOP_K` Hits.
7. **`sources`-Event** wird sofort gesendet (Frontend kann die
   Sources-Panel füllen während das Modell noch lädt).
8. Wenn keine Hits über Threshold: leeres `citations`-Event + `done`
   → Frontend zeigt "keine belastbaren Stellen".
9. **Prompt** wird gebaut (Neutral oder Persona) mit:
   - Strikten Regeln
   - **Citation Whitelist** (nur retrieved Pages erlaubt — verhindert
     Page-Leak aus Few-Shot-Beispielen)
   - Retrieved Chunks mit `[PARTEI – Seite X]` Vorspann
10. **Streaming via OpenAILLM** (OpenAI SDK gegen `api.openai.com`
    bzw. `OPENAI_BASE_URL`).
11. Jedes Token → `token`-Event über SSE.
12. **Citation Verifier** parsed nach `done`: Regex
    `[(PARTEI) – Seite (N)]` aus der Antwort, prüft gegen
    retrieved (party, page)-Set. Verified vs unverified.
13. `citations`-Event mit beiden Listen. Frontend hebt
    unverifizierte Citations als gestrichelte Pille hervor.
14. `done`-Event schließt den Stream.

---

## Eigenschaften

- **Retrieval-lokal, Inferenz-cloud**: ChromaDB, BM25-Index und alle
  Wahlprogramm-Daten bleiben auf der Maschine; LLM- und
  Embedding-Calls gehen an die OpenAI-API (`OPENAI_API_KEY`
  erforderlich).
- **Streaming-first**: SSE liefert Sources sofort, Tokens während sie
  generiert werden, Citations ans Ende.
- **Faithfulness by Design**: Citation-Whitelist im Prompt + Post-hoc
  Verifier — Halluzinationen werden im UI als unverifiziert markiert.
- **Endpoint-konfigurierbar**: `OPENAI_BASE_URL` erlaubt Azure/Proxy/
  einen anderen OpenAI-kompatiblen Endpunkt, ohne Code-Änderung.

Siehe [`PIPELINE.md`](PIPELINE.md) für jede Stufe im Detail und
[`DESIGN-DECISIONS.md`](DESIGN-DECISIONS.md) für die Trade-Offs hinter
den oben getroffenen Entscheidungen.
