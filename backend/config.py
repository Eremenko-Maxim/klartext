"""Application settings loaded from environment variables and .env.

All knobs have defaults that match ``.env.example`` so the app boots
cleanly in dev. Production callers should still create a ``.env`` to
avoid surprises (e.g. CORS, log level).
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # OpenAI — api key kommt aus .env, NICHT hier hartkodiert (leerer Default).
    openai_api_key: str = ""
    openai_base_url: str | None = None  # None → api.openai.com; setzen für Azure/Proxy
    openai_model_main: str = "gpt-4o-mini"
    openai_model_helper: str = "gpt-4o-mini"
    openai_model_rerank: str = "gpt-4o-mini"  # muss logprobs unterstützen
    openai_max_tokens: int = 1024

    # Embeddings (OpenAI)
    embedding_model: str = "text-embedding-3-small"
    embedding_dimensions: int | None = None  # optional: dims pinnen (z.B. 1024)

    # Storage
    chromadb_path: Path = Path("chromadb")

    # Retrieval + reranking
    retrieval_top_k_dense: int = 30
    retrieval_top_k_sparse: int = 30
    rerank_candidate_pool: int = 12  # wie viele Hits der Reranker per API scort
    rerank_top_k: int = 5
    rerank_score_threshold: float = 0.3

    # Feature flags
    query_expansion_enabled: bool = True
    contextual_enrichment_enabled: bool = True
    ingest_enrichment_concurrency: int = 8

    # API
    cors_origin: str = "http://localhost:5173"
    log_level: str = "INFO"

    @property
    def bm25_path(self) -> Path:
        return self.chromadb_path / "bm25_index.pkl"

    @property
    def enrichment_cache_path(self) -> Path:
        return self.chromadb_path / "enrichment_cache.json"


def get_settings() -> Settings:
    return Settings()
