"""FastAPI app: ``/health`` and ``/chat`` (SSE) endpoints.

The runtime pipeline lives in a ``Services`` container that's injected
once at app creation. Production callers use ``create_app()`` with no
arguments, which builds real services from environment settings; tests
pass a hand-built ``Services`` so they don't need ChromaDB or a live
OpenAI connection.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Annotated, Any

import structlog
from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from sse_starlette.sse import EventSourceResponse
from starlette.concurrency import run_in_threadpool

from backend.citation_verifier import verify_citations
from backend.config import Settings, get_settings
from backend.llm import GenerationConfig, OpenAILLM
from backend.models import (
    ChatRequest,
    CitationItem,
    CitationsPayload,
    HealthResponse,
    SourceItem,
)
from backend.prompt_builder import (
    Message,
    build_neutral_prompt,
    build_persona_prompt,
)
from backend.reranker import LogProbReranker
from backend.retriever import HybridRetriever, expand_query

log = structlog.get_logger(__name__)


@dataclass
class Services:
    settings: Settings
    retriever: HybridRetriever
    reranker: LogProbReranker
    main_llm: OpenAILLM
    helper_llm: OpenAILLM
    persona_tweets: dict[str, list[str]]
    # ``llm_probe`` returns whether the LLM backend is reachable.
    llm_probe: Callable[[], bool]
    chromadb_probe: Callable[[], int]
    bm25_probe: Callable[[], bool]


def get_services(request: Request) -> Services:
    return request.app.state.services


def _text_preview(text: str, *, n: int = 200) -> str:
    return text[:n].rstrip()


def _sources_payload(hits) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    for hit in hits:
        meta = hit.metadata
        items.append(
            SourceItem(
                chunk_id=hit.chunk_id,
                party=str(meta.get("party", "")),
                page=int(meta.get("page", 0)),
                section_path=str(meta.get("section_path", "")),
                score=float(hit.score),
                text_preview=_text_preview(hit.text),
            ).model_dump()
        )
    return items


def _citations_payload(verification) -> dict[str, Any]:
    def _item(c) -> dict[str, Any]:
        return CitationItem(party=c.party, page=c.page, raw=c.raw).model_dump()

    return CitationsPayload(
        verified=[_item(c) for c in verification.verified],
        unverified=[_item(c) for c in verification.unverified],
    ).model_dump()


async def _stream_chat(req: ChatRequest, services: Services) -> AsyncIterator[dict[str, Any]]:
    settings = services.settings

    queries = await run_in_threadpool(
        expand_query,
        req.query,
        llm=services.helper_llm,
        enabled=settings.query_expansion_enabled,
    )

    raw_hits = await run_in_threadpool(
        services.retriever.retrieve,
        queries,
        top_k=max(settings.retrieval_top_k_dense, settings.retrieval_top_k_sparse),
        dense_top_k=settings.retrieval_top_k_dense,
        sparse_top_k=settings.retrieval_top_k_sparse,
        party_filter=req.party_filter,
    )
    # Cap the candidate pool the reranker scores — each hit is one API call.
    candidates = raw_hits[: settings.rerank_candidate_pool]
    reranked = await run_in_threadpool(
        services.reranker.rerank,
        query=req.query,
        hits=candidates,
        top_k=settings.rerank_top_k,
    )

    yield {"event": "sources", "data": json.dumps(_sources_payload(reranked.hits))}

    if reranked.below_threshold or not reranked.hits:
        log.info(
            "chat.empty_context",
            below_threshold=reranked.below_threshold,
            query=req.query,
        )
        yield {
            "event": "citations",
            "data": json.dumps(CitationsPayload(verified=[], unverified=[]).model_dump()),
        }
        yield {"event": "done", "data": "{}"}
        return

    history_msgs = [Message(role=m.role, content=m.content) for m in req.history]
    if req.politician:
        messages = build_persona_prompt(
            query=req.query,
            hits=reranked.hits,
            politician_name=req.politician,
            tweets=services.persona_tweets.get(req.politician, []),
            history=history_msgs,
        )
    else:
        messages = build_neutral_prompt(
            query=req.query,
            hits=reranked.hits,
            history=history_msgs,
        )

    parts: list[str] = []
    token_iter = services.main_llm.chat_stream(messages)

    sentinel = object()

    def _next_token():
        try:
            return next(token_iter)
        except StopIteration:
            return sentinel

    while True:
        token = await run_in_threadpool(_next_token)
        if token is sentinel:
            break
        parts.append(token)
        yield {"event": "token", "data": json.dumps({"text": token})}

    answer = "".join(parts)
    verification = verify_citations(answer, reranked.hits)
    yield {"event": "citations", "data": json.dumps(_citations_payload(verification))}
    yield {"event": "done", "data": "{}"}


_ServicesDep = Annotated[Services, Depends(get_services)]


def _register_routes(app: FastAPI) -> None:
    @app.get("/health", response_model=HealthResponse)
    async def health(services: _ServicesDep) -> HealthResponse:
        llm_ok = bool(services.llm_probe())
        chunks = int(services.chromadb_probe())
        bm25_ok = bool(services.bm25_probe())
        chromadb_ok = chunks > 0
        status = "ok" if (llm_ok and chromadb_ok and bm25_ok) else "degraded"
        return HealthResponse(
            status=status,
            llm=llm_ok,
            chromadb=chromadb_ok,
            bm25=bm25_ok,
            chunks=chunks,
        )

    @app.post("/chat")
    async def chat(req: ChatRequest, services: _ServicesDep) -> EventSourceResponse:
        return EventSourceResponse(_stream_chat(req, services))


def _register_cors(app: FastAPI, settings: Settings) -> None:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=[settings.cors_origin],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )


def create_app(services: Services | None = None) -> FastAPI:
    """Build the FastAPI app.

    When ``services`` is provided (tests), they're attached directly.
    Otherwise the lifespan builds the real production stack on startup.
    """
    if services is not None:
        app = FastAPI(title="Klartext")
        app.state.services = services
        _register_cors(app, services.settings)
        _register_routes(app)
        return app

    @asynccontextmanager
    async def lifespan(fastapi_app: FastAPI):
        settings = get_settings()
        fastapi_app.state.services = build_production_services(settings)
        log.info("app.started", model=settings.openai_model_main)
        yield

    app = FastAPI(title="Klartext", lifespan=lifespan)
    _register_cors(app, get_settings())
    _register_routes(app)
    return app


def _build_openai_client(settings: Settings):
    """Construct the OpenAI client. The api key is loaded from ``.env`` via
    ``Settings`` and passed explicitly — pydantic-settings does not export it
    to ``os.environ``, so the SDK would not pick it up otherwise."""
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)


def _build_llm(settings: Settings, client) -> tuple[OpenAILLM, OpenAILLM, Callable[[], bool]]:
    """Build (main_llm, helper_llm, probe) against the OpenAI client."""
    main_cfg = GenerationConfig(
        model=settings.openai_model_main, num_ctx=settings.openai_max_tokens
    )
    helper_cfg = GenerationConfig(
        model=settings.openai_model_helper, num_ctx=settings.openai_max_tokens
    )
    main_llm = OpenAILLM(completions=client.chat.completions, config=main_cfg)
    helper_llm = OpenAILLM(completions=client.chat.completions, config=helper_cfg)

    def _probe() -> bool:
        try:
            client.models.list()
        except Exception:
            return False
        return True

    return main_llm, helper_llm, _probe


def build_production_services(settings: Settings) -> Services:
    """Wire up the real OpenAI LLM + embeddings + ChromaDB + BM25 stack."""
    import json as _json
    from pathlib import Path as _Path

    import chromadb
    from backend.bm25_index import Bm25Index

    chroma_client = chromadb.PersistentClient(path=str(settings.chromadb_path))
    manifestos = chroma_client.get_or_create_collection("klartext_manifestos")

    if not settings.bm25_path.exists():
        raise RuntimeError(
            f"BM25 index missing at {settings.bm25_path}. Run scripts/ingest.py first."
        )
    bm25 = Bm25Index.load(settings.bm25_path)

    client = _build_openai_client(settings)

    class _Embedder:
        def embed(self, texts):
            kwargs = (
                {"dimensions": settings.embedding_dimensions}
                if settings.embedding_dimensions
                else {}
            )
            resp = client.embeddings.create(
                model=settings.embedding_model, input=list(texts), **kwargs
            )
            return [d.embedding for d in resp.data]

    main_llm, helper_llm, llm_probe = _build_llm(settings, client)

    reranker = LogProbReranker(
        completions=client.chat.completions,
        model=settings.openai_model_rerank,
        threshold=settings.rerank_score_threshold,
    )

    retriever = HybridRetriever(collection=manifestos, bm25=bm25, embedder=_Embedder())

    persona_tweets: dict[str, list[str]] = {}
    tweets_dir = _Path("data/tweets")
    for path in sorted(tweets_dir.glob("*.json")):
        if path.name.startswith("_"):
            continue
        data = _json.loads(path.read_text(encoding="utf-8"))
        persona_tweets[data["politician"]] = [t["text"] for t in data.get("tweets", [])]

    return Services(
        settings=settings,
        retriever=retriever,
        reranker=reranker,
        main_llm=main_llm,
        helper_llm=helper_llm,
        persona_tweets=persona_tweets,
        llm_probe=llm_probe,
        chromadb_probe=manifestos.count,
        bm25_probe=lambda: settings.bm25_path.exists(),
    )


app = create_app()
