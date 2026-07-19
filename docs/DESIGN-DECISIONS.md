# Design-Entscheidungen

Die Stationen, an denen wir die Architektur gegen einen schmerzhaften
Trade-off entschieden haben. Jeder Eintrag: Problem, Lösung, was wir
aufgegeben haben.

---

## 1. OpenAI Chat Completions statt lokalem MLX/Ollama-Stack

**Problem:** Der ursprüngliche Stack (`mlx-lm --server` als Default,
Ollama als Escape-Hatch) hielt alle Inferenz lokal auf Apple Silicon,
brauchte dafür aber einen laufenden lokalen Server-Prozess, war
plattformgebunden (M1+) und Thinking-fähige Modelle (Qwen3, Gemma)
kosteten 30–150 s TTFB ohne den `enable_thinking`-Workaround.

**Lösung:** `backend/llm.py:OpenAILLM` bleibt unverändert — der Wrapper
war von Anfang an ein generischer Chat-Completions-Client. Nur die
Client-Konstruktion in `backend/main.py:_build_llm` wechselt auf einen
echten OpenAI-Client (`api_key` aus `.env`, `base_url` optional über
`OPENAI_BASE_URL` für Azure/Proxy). `gpt-4o-mini` unterstützt kein
Thinking im Sinne von Qwen3/Gemma, daher entfällt der
`extra_body={"chat_template_kwargs": ...}`-Workaround komplett.

**Trade-off:** Kein lokales Modell-Hosting mehr nötig, aber jede Query
kostet API-Calls (Generation + Helper + bis zu
`RERANK_CANDIDATE_POOL` Rerank-Calls) und schickt Wahlprogramm-
Auszüge + Nutzerfragen an OpenAI. Plattformunabhängig statt
Apple-Silicon-gebunden.

---

## 2. `gpt-4o-mini` als Default-LLM

**Problem:** Größere Modelle (`gpt-4o`) liefern hochwertigere Antworten,
kosten aber ein Vielfaches pro Token — für ein Hochschulprojekt mit
begrenztem Budget unwirtschaftlich als Default.

**Lösung:** `gpt-4o-mini` für alle drei Rollen (Generation, Helper,
Reranking) — ein Modell, drei Konfig-Variablen
(`OPENAI_MODEL_MAIN`/`_HELPER`/`_RERANK`), einzeln überschreibbar.
Citation-Discipline kommt nicht von alleine — auch günstigere Modelle
ignorieren das `[PARTEI – Seite X]`-Format ohne Anleitung. Daher
Few-Shot-Beispiele im System-Prompt + explizite Whitelist der erlaubten
Citations (siehe Punkt 4).

**Trade-off:** Antworten knapper/einfacher als bei `gpt-4o`. Für A/B-
Vergleiche einfach `OPENAI_MODEL_MAIN=gpt-4o` setzen — kein
Code-Zweig nötig, da beide Modelle denselben `OpenAILLM`-Wrapper
durchlaufen.

---

## 3. OpenAI Embeddings statt BGE-M3

**Problem:** `mlx-community/bge-m3-mlx-8bit` via `mlx-embeddings` war
performant (~80 ms/Query) und Apple-Silicon-lokal, hielt das Projekt
aber an einen plattformgebundenen Inferenz-Stack gebunden — passend
zur ursprünglichen "alles lokal"-Prämisse, nicht mehr zur OpenAI-
Migration.

**Lösung:** `text-embedding-3-small` via OpenAI Embeddings-API,
gebatcht (~256 Texte/Call) sowohl beim Ingest
(`scripts/ingest.py:OpenAIEmbedder`) als auch zur Query-Zeit
(`backend/main.py:_Embedder`). `EMBEDDING_DIMENSIONS` erlaubt
optional eine kleinere Dimension (API-seitiges Truncation) für
Speicher-/Latenz-Trade-offs.

**Trade-off:** Netzwerk-Latenz statt lokaler Inferenz; Re-Ingestion
nach jedem Embedding-Modell-Wechsel zwingend, da ChromaDB-Collections
an eine feste Dimension gebunden sind (1024 bei BGE-M3 → 1536 bei
`text-embedding-3-small`, inkompatibler Vektorraum).

---

## 4. Citation Whitelist + Few-Shot statt nur Rules

**Problem:** Kleine/günstige instruct-LLMs (z. B. `gpt-4o-mini` ohne
Anleitung) ignorieren abstrakte Regeln wie "Jede Aussage mit
[PARTEI – Seite X] zitieren".
Smoke-Tests zeigten 0 Citations in der Antwort. Few-Shot-Beispiele
mit konkreten Page-Nummern (`Seite 2`, `Seite 12`) führten dann zu
einem zweiten Bug: Modell **kopierte die Beispiel-Pages literally**
statt die tatsächlich retrieved Pages zu nutzen.

**Lösung:** Zwei Layer im System-Prompt:

1. **Explizite Whitelist** der zulässigen `[PARTEI – Seite X]`-Strings,
   dynamisch gebaut aus den retrieved Hits
   (`build_citation_whitelist()`).
2. Few-Shot-Beispiele bleiben für Format-Demo, aber die Whitelist
   überschreibt sie als Constraint.

**Trade-off:** ~150 zusätzliche System-Prompt-Tokens. Da `RERANK_TOP_K=5`
(siehe Punkt 5), nicht weiter problematisch.

---

## 5. `RERANK_CANDIDATE_POOL=12` als Kosten-Deckel fürs Reranking

**Problem:** Der Log-Prob-Reranker macht einen API-Call **pro Hit** im
RRF-Pool. Ungekappt wären das bis zu 30 Calls pro Query (`top_k` aus
Retrieval) — auf einer bezahlten API der dominante Kosten- und
Latenztreiber, ganz anders als beim lokalen mlx-lm-Server, wo ein
zusätzlicher Call quasi kostenlos war.

**Lösung:** `backend/main.py:_stream_chat` kappt den RRF-Pool vor dem
Rerank auf `RERANK_CANDIDATE_POOL` (default 12) —
`raw_hits[:settings.rerank_candidate_pool]`. Reduziert API-Calls pro
Query deutlich bei überschaubarem Recall-Verlust, da RRF die
relevantesten Kandidaten ohnehin nach vorne sortiert.

**Trade-off:** Chunks jenseits des Pools werden nie gerankt, selbst
wenn sie relevant wären. `RERANK_SCORE_THRESHOLD=0.3` bleibt als
zweite Filterstufe bestehen.

---

## 6. Kein Thinking-Mode-Workaround mehr nötig

**Problem:** Im MLX/Ollama-Stack lieferten Thinking-fähige Modelle
(Qwen3, Gemma) einen internen Chain-of-Thought-Pass, der 30–150 s TTFB
kostete und beim Log-Prob-Reranker (`max_tokens=1`) den ersten Token
auf „Thinking" statt „Ja/Nein" umlenkte — Score 0.0 für alle Chunks.
Der Fix war `extra_body={"chat_template_kwargs":
{"enable_thinking": False}}` in jedem `completions.create()`-Call.

**Lösung:** `gpt-4o-mini` (Non-Reasoning-Modell) hat dieses Verhalten
nicht — der `extra_body`-Kwarg wurde ersatzlos aus `llm.py` und
`reranker.py` entfernt.

**Trade-off:** Reasoning-Modelle der o-Serie liefern **keine**
logprobs und sind daher für `OPENAI_MODEL_RERANK` ungeeignet — bei
einem Wechsel auf ein Reasoning-Modell für die Rolle bewusst ein
Non-Reasoning-Modell für den Reranker behalten.

---

## 7. Threadpool-Wrap im SSE-Endpoint

**Problem:** Alle Modell-Calls (OpenAI Chat Completions, OpenAI
Embeddings) sind synchron blockierend (OpenAI SDK ist kein `async`-
Client hier). Direkt im async-Generator `_stream_chat` aufgerufen
blockieren sie den Event-Loop — `/health` antwortet nicht, SSE-Frames
können nicht ausgespielt werden, Frontend sieht Stille während der
API-Latenz.

**Lösung:** `starlette.concurrency.run_in_threadpool` um jeden
Modell-Call. Der Token-Iterator von `OpenAILLM.chat_stream` wird per
`next()` in einer Schleife auf dem Threadpool gepumpt, ein Token nach
dem anderen.

**Trade-off:** Etwas mehr Code. Aber `/health` antwortet jetzt sub-100ms
auch während einer laufenden Inferenz, und SSE-Tokens fließen
sofort.

---

## 8. CRLF-Normalisierung im Frontend-SSE-Parser

**Problem:** `sse-starlette` emittiert Felder mit `\r\n` und Event-
Blöcke mit `\r\n\r\n`. Der Frontend-Parser suchte nur nach `\n\n` →
fand nie das Event-Ende → Buffer wuchs unbegrenzt → keine Frames an
den Reducer → Frontend zeigte "keine belastbaren Stellen", obwohl
das Backend sauber gestreamt hat.

**Lösung:** `decoder.decode(...).replace(/\r\n/g, '\n')` in jedem
Chunk normalisiert CRLF zu LF bevor der `\n\n`-Scan läuft.

**Trade-off:** Minimaler Overhead pro Chunk (typisch <1 ms). Macht
den Parser robust gegen beide Line-Ending-Stile.

---

## 9. Forward-Compat Seam in `frontend/src/api/chatStream.js`

**Problem:** Während der Design-Integration (Session F) war Backend
noch nicht stabil/fertig. Komponenten brauchten Mock-Daten zum
Stylen. Ein nachträglicher Refactor "Mock → echte SSE" hätte das
Reducer-/Dispatcher-Logic-Layer ändern müssen.

**Lösung:** `chatStream({...})` ist async-Iterable, yielded
`{event, data}`-Frames. Diese Form bedienen sowohl `mockStream` als
auch der reale Fetch-Parser. Reducer dispatcht ungebunden vom Source.
`?scenario=streaming` switcht zur Laufzeit zwischen Backend und Mock.

**Trade-off:** Etwas mehr Bootstrap-Code im `chatStream.js`. Lohnt
sich — `VITE_USE_MOCKS=true` blockiert das echte Netzwerk komplett,
nützlich für Storybook-Demos und Offline-Design-Review.

---

Weitere Details zu jedem Punkt siehe Modulen direkt:

- `backend/llm.py` (OpenAILLM, Chat-Completions-Wrapper)
- `backend/reranker.py` (Log-Prob Ja/Nein, Candidate-Pool-Cap)
- `backend/prompt_builder.py` (Whitelist, Few-Shot)
- `backend/main.py` (Threadpool, SSE-Event-Reihenfolge)
- `frontend/src/api/chatStream.js` (Mock-Seam, CRLF)
- `frontend/src/state/chatStore.js` (Reducer-Actions)
