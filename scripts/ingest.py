"""End-to-end ingestion pipeline.

Manifestos:   PDF -> Markdown pages -> chunks -> enriched -> embedded
              -> ChromaDB (``klartext_manifestos``) + BM25 pickle.
Tweets:       JSON -> embedded -> ChromaDB (``klartext_tweets``).

The orchestration functions take the LLM, embedder, and collection as
arguments so they can be exercised in unit tests with fakes. ``main()``
wires up the real OpenAI helper LLM + OpenAI embeddings + ChromaDB stack
and is what ``uv run python scripts/ingest.py`` calls.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from chromadb import Collection

import structlog

from backend.bm25_index import Bm25Index
from backend.chunker import Chunk, chunk_document
from backend.enricher import ContextEnricher, EnrichedChunk
from backend.pdf_parser import parse_pdf

log = structlog.get_logger(__name__)


class Embedder(Protocol):
    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


@dataclass(frozen=True)
class IngestReport:
    parties: list[str]
    chunks_total: int
    bm25_path: Path | None


def party_from_pdf_path(path: Path) -> str:
    return Path(path).stem.lower()


def process_pdf(
    path: Path,
    *,
    party: str | None = None,
    chunk_size: int = 500,
    overlap: int = 100,
) -> list[Chunk]:
    party = party or party_from_pdf_path(path)
    doc = parse_pdf(path, party=party)
    return chunk_document(doc, chunk_size=chunk_size, overlap=overlap)


def _metadata(chunk: EnrichedChunk, source_pdf: Path | str) -> dict:
    return {
        "party": chunk.party,
        "section_path": chunk.section_path,
        "page": chunk.page,
        "chunk_id": chunk.chunk_id,
        "context": chunk.context,
        "source_pdf": str(source_pdf),
    }


def ingest_manifestos(
    *,
    manifestos_dir: Path,
    enricher: ContextEnricher,
    embedder: Embedder,
    collection: Collection,
    bm25_path: Path,
    chunk_size: int = 500,
    overlap: int = 100,
) -> IngestReport:
    manifestos_dir = Path(manifestos_dir)
    pdfs = sorted(manifestos_dir.glob("*.pdf"))
    log.info("ingest.manifestos.scan", pdf_count=len(pdfs), pdfs=[p.name for p in pdfs])

    if not pdfs:
        log.warning("ingest.no_pdfs", dir=str(manifestos_dir))
        return IngestReport(parties=[], chunks_total=0, bm25_path=None)

    parties: list[str] = []
    all_enriched: list[EnrichedChunk] = []
    source_by_id: dict[str, Path] = {}

    for pdf in pdfs:
        party = party_from_pdf_path(pdf)
        parties.append(party)
        file_mb = pdf.stat().st_size / 1_048_576

        log.info("ingest.pdf.parse.start", party=party, file=pdf.name, size_mb=round(file_mb, 2))
        t0 = time.monotonic()
        doc = parse_pdf(pdf, party=party)
        parse_s = time.monotonic() - t0
        log.info(
            "ingest.pdf.parse.done",
            party=party,
            pages=len(doc.pages),
            elapsed_s=round(parse_s, 2),
        )

        chunks = chunk_document(doc, chunk_size=chunk_size, overlap=overlap)
        log.info(
            "ingest.pdf.chunk.done",
            party=party,
            chunks=len(chunks),
            chunk_size=chunk_size,
            overlap=overlap,
        )

        log.info("ingest.pdf.enrich.start", party=party, chunks=len(chunks))
        t0 = time.monotonic()
        enriched = enricher.enrich_batch(chunks)
        enrich_s = time.monotonic() - t0
        log.info(
            "ingest.pdf.enrich.done",
            party=party,
            enriched=len(enriched),
            elapsed_s=round(enrich_s, 2),
            per_chunk_s=round(enrich_s / len(enriched), 2) if enriched else 0,
        )

        all_enriched.extend(enriched)
        for e in enriched:
            source_by_id[e.chunk_id] = pdf

    if not all_enriched:
        log.warning("ingest.no_chunks", dir=str(manifestos_dir))
        return IngestReport(parties=parties, chunks_total=0, bm25_path=None)

    log.info("ingest.embed.start", total_chunks=len(all_enriched))
    t0 = time.monotonic()
    texts = [e.text for e in all_enriched]
    embeddings = embedder.embed(texts)
    embed_s = time.monotonic() - t0
    log.info(
        "ingest.embed.done",
        total_chunks=len(all_enriched),
        dims=len(embeddings[0]) if embeddings else 0,
        elapsed_s=round(embed_s, 2),
    )

    log.info("ingest.chromadb.write.start", chunks=len(all_enriched))
    t0 = time.monotonic()
    collection.add(
        ids=[e.chunk_id for e in all_enriched],
        embeddings=embeddings,
        metadatas=[_metadata(e, source_by_id[e.chunk_id]) for e in all_enriched],
        documents=texts,
    )
    log.info(
        "ingest.chromadb.write.done",
        chunks=len(all_enriched),
        elapsed_s=round(time.monotonic() - t0, 2),
    )

    log.info("ingest.bm25.build.start", chunks=len(all_enriched))
    t0 = time.monotonic()
    bm25 = Bm25Index.build({e.chunk_id: e.text for e in all_enriched})
    bm25.save(bm25_path)
    log.info(
        "ingest.bm25.build.done", path=str(bm25_path), elapsed_s=round(time.monotonic() - t0, 2)
    )

    log.info(
        "ingest.manifestos.complete",
        parties=parties,
        chunks_total=len(all_enriched),
    )
    return IngestReport(parties=parties, chunks_total=len(all_enriched), bm25_path=bm25_path)


def ingest_tweets(
    *,
    tweets_dir: Path,
    embedder: Embedder,
    collection: Collection,
) -> int:
    tweets_dir = Path(tweets_dir)
    json_files = [p for p in sorted(tweets_dir.glob("*.json")) if not p.name.startswith("_")]
    log.info("ingest.tweets.scan", file_count=len(json_files))

    items: list[tuple[str, str, dict]] = []
    for path in json_files:
        data = json.loads(path.read_text(encoding="utf-8"))
        politician = data["politician"]
        tweet_count = len(data.get("tweets", []))
        log.info("ingest.tweets.file", politician=politician, tweets=tweet_count, file=path.name)
        for idx, tweet in enumerate(data.get("tweets", [])):
            tweet_id = f"{politician}_{idx}"
            text = tweet["text"]
            meta = {
                "politician": politician,
                "party": data.get("party", ""),
                "name": data.get("name", ""),
                "topic": tweet.get("topic", ""),
                "date": tweet.get("date", ""),
                "source_url": tweet.get("source_url", ""),
            }
            items.append((tweet_id, text, meta))

    if not items:
        log.info("ingest.tweets.skip", reason="no items found")
        return 0

    log.info("ingest.tweets.embed.start", total=len(items))
    t0 = time.monotonic()
    embeddings = embedder.embed([t for _, t, _ in items])
    log.info(
        "ingest.tweets.embed.done", total=len(items), elapsed_s=round(time.monotonic() - t0, 2)
    )

    collection.add(
        ids=[i for i, _, _ in items],
        embeddings=embeddings,
        metadatas=[m for _, _, m in items],
        documents=[t for _, t, _ in items],
    )
    log.info("ingest.tweets.done", count=len(items))
    return len(items)


def _build_helper_llm(settings, client):
    """Build the helper LLM (query-independent enrichment role) against OpenAI.

    The enricher only needs ``generate(prompt) -> str``, which
    ``OpenAILLM`` satisfies.
    """
    from backend.llm import GenerationConfig, OpenAILLM

    cfg = GenerationConfig(model=settings.openai_model_helper, num_ctx=settings.openai_max_tokens)
    return OpenAILLM(completions=client.chat.completions, config=cfg)


def _openai_client(settings):
    """OpenAI client for ingestion. api key comes from ``.env`` via ``Settings``
    and is passed explicitly (pydantic-settings does not export it to the env)."""
    from openai import OpenAI

    return OpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)


def main() -> None:
    """CLI entry. Wires up the OpenAI helper LLM + embeddings + ChromaDB."""
    from dotenv import load_dotenv

    import chromadb
    from backend.config import get_settings

    load_dotenv()
    settings = get_settings()
    project_root = Path(__file__).resolve().parent.parent
    manifestos_dir = project_root / "data" / "manifestos"
    tweets_dir = project_root / "data" / "tweets"
    chromadb_path = settings.chromadb_path
    bm25_path = settings.bm25_path

    client = _openai_client(settings)
    helper_llm = _build_helper_llm(settings, client)

    class OpenAIEmbedder:
        def embed(self, texts: Sequence[str], batch_size: int = 256) -> list[list[float]]:
            text_list = list(texts)
            all_embeds: list[list[float]] = []
            n_batches = (len(text_list) + batch_size - 1) // batch_size
            kwargs = (
                {"dimensions": settings.embedding_dimensions}
                if settings.embedding_dimensions
                else {}
            )
            for idx, i in enumerate(range(0, len(text_list), batch_size)):
                batch = text_list[i : i + batch_size]
                log.debug("ingest.embed.batch", batch=idx + 1, of=n_batches, size=len(batch))
                resp = client.embeddings.create(
                    model=settings.embedding_model, input=batch, **kwargs
                )
                all_embeds.extend(d.embedding for d in resp.data)
            return all_embeds

    enrichment_enabled = settings.contextual_enrichment_enabled
    log.info(
        "ingest.config",
        model=settings.openai_model_helper,
        embedding_model=settings.embedding_model,
        enrichment=enrichment_enabled,
        chromadb_path=str(chromadb_path),
    )
    enricher = ContextEnricher(
        llm=helper_llm,
        cache_path=settings.enrichment_cache_path,
        enabled=enrichment_enabled,
        max_workers=settings.ingest_enrichment_concurrency,
    )

    chroma_client = chromadb.PersistentClient(path=str(chromadb_path))
    manifestos_coll = chroma_client.get_or_create_collection("klartext_manifestos")
    tweets_coll = chroma_client.get_or_create_collection("klartext_tweets")

    embedder = OpenAIEmbedder()

    t_total = time.monotonic()
    log.info("ingest.start", manifestos_dir=str(manifestos_dir), tweets_dir=str(tweets_dir))

    report = ingest_manifestos(
        manifestos_dir=manifestos_dir,
        enricher=enricher,
        embedder=embedder,
        collection=manifestos_coll,
        bm25_path=bm25_path,
    )

    n_tweets = ingest_tweets(tweets_dir=tweets_dir, embedder=embedder, collection=tweets_coll)

    log.info(
        "ingest.done",
        manifesto_chunks=report.chunks_total,
        parties=report.parties,
        tweets=n_tweets,
        total_elapsed_s=round(time.monotonic() - t_total, 2),
    )


if __name__ == "__main__":
    main()
