"""Tests for the application settings loader.

Settings are read from environment variables (and optionally a .env
file). All knobs have safe defaults so the app can boot in dev.
"""

from __future__ import annotations

import pytest

from backend.config import Settings


def test_settings_defaults(monkeypatch: pytest.MonkeyPatch):
    for var in [
        "OPENAI_API_KEY",
        "OPENAI_BASE_URL",
        "OPENAI_MODEL_MAIN",
        "OPENAI_MODEL_HELPER",
        "OPENAI_MODEL_RERANK",
        "OPENAI_MAX_TOKENS",
        "EMBEDDING_MODEL",
        "EMBEDDING_DIMENSIONS",
        "CHROMADB_PATH",
        "RETRIEVAL_TOP_K_DENSE",
        "RETRIEVAL_TOP_K_SPARSE",
        "RERANK_CANDIDATE_POOL",
        "RERANK_TOP_K",
        "RERANK_SCORE_THRESHOLD",
        "QUERY_EXPANSION_ENABLED",
        "CONTEXTUAL_ENRICHMENT_ENABLED",
        "CORS_ORIGIN",
        "LOG_LEVEL",
    ]:
        monkeypatch.delenv(var, raising=False)

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.openai_api_key == ""
    assert s.openai_base_url is None
    assert s.openai_model_main == "gpt-4o-mini"
    assert s.openai_model_helper == "gpt-4o-mini"
    assert s.openai_model_rerank == "gpt-4o-mini"
    assert s.openai_max_tokens == 1024
    assert s.embedding_model == "text-embedding-3-small"
    assert s.embedding_dimensions is None
    assert str(s.chromadb_path) == "chromadb"
    assert s.retrieval_top_k_dense == 30
    assert s.retrieval_top_k_sparse == 30
    assert s.rerank_candidate_pool == 12
    assert s.rerank_top_k == 5
    assert s.rerank_score_threshold == pytest.approx(0.3)
    assert s.query_expansion_enabled is True
    assert s.contextual_enrichment_enabled is True
    assert s.cors_origin == "http://localhost:5173"
    assert s.log_level == "INFO"


def test_settings_reads_environment_variables(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test")
    monkeypatch.setenv("OPENAI_BASE_URL", "https://proxy.example.com/v1")
    monkeypatch.setenv("OPENAI_MODEL_MAIN", "gpt-4o")
    monkeypatch.setenv("OPENAI_MAX_TOKENS", "2048")
    monkeypatch.setenv("EMBEDDING_MODEL", "text-embedding-3-large")
    monkeypatch.setenv("RERANK_CANDIDATE_POOL", "8")
    monkeypatch.setenv("RERANK_SCORE_THRESHOLD", "0.45")
    monkeypatch.setenv("QUERY_EXPANSION_ENABLED", "false")
    monkeypatch.setenv("CORS_ORIGIN", "http://example.com")

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert s.openai_api_key == "sk-test"
    assert s.openai_base_url == "https://proxy.example.com/v1"
    assert s.openai_model_main == "gpt-4o"
    assert s.openai_max_tokens == 2048
    assert s.embedding_model == "text-embedding-3-large"
    assert s.rerank_candidate_pool == 8
    assert s.rerank_score_threshold == pytest.approx(0.45)
    assert s.query_expansion_enabled is False
    assert s.cors_origin == "http://example.com"


def test_bm25_path_derives_from_chromadb_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHROMADB_PATH", "/tmp/klartext-chroma")

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert str(s.bm25_path) == "/tmp/klartext-chroma/bm25_index.pkl"


def test_enrichment_cache_path_derives_from_chromadb_path(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("CHROMADB_PATH", "/tmp/klartext-chroma")

    s = Settings(_env_file=None)  # type: ignore[call-arg]

    assert str(s.enrichment_cache_path) == "/tmp/klartext-chroma/enrichment_cache.json"
