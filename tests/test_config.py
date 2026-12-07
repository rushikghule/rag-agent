"""Tests for configuration profile loading and validation (FR-24)."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_assistant.config import AppSettings, ChunkingSettings, RetrievalSettings, load_settings


@pytest.mark.parametrize(
    ("profile", "expected_collection", "expected_log"),
    [
        ("local", "knowledge_base", "INFO"),
        ("dev", "knowledge_base_dev", "DEBUG"),
        ("eval", "knowledge_base_eval", "INFO"),
    ],
)
def test_load_all_profiles(
    profile: str,
    expected_collection: str,
    expected_log: str,
) -> None:
    """All three BRD profiles load cleanly with expected defaults."""
    settings = load_settings(profile=profile)  # type: ignore[arg-type]

    assert settings.profile == profile
    assert settings.privacy.allow_outbound is False
    assert settings.ollama.generator_model == "qwen3.5:4b"
    assert settings.ollama.embedding_model == "qwen3-embedding:0.6b"
    assert settings.ollama.embedding_dimension == 1024
    assert settings.storage.collection_name == expected_collection
    assert settings.logging.level == expected_log


def test_env_overrides_toml_and_selects_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """RAG_* environment variables select profiles and override nested fields."""
    monkeypatch.setenv("RAG_PROFILE", "eval")
    monkeypatch.setenv("RAG_RETRIEVAL__TOP_K", "7")

    settings = load_settings()

    assert settings.profile == "eval"
    assert settings.retrieval.top_k == 7
    assert settings.retrieval.candidate_k == 20


def test_explicit_profile_overrides_env_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    """Explicit profile argument takes precedence over RAG_PROFILE."""
    monkeypatch.setenv("RAG_PROFILE", "eval")

    settings = load_settings(profile="dev")

    assert settings.profile == "dev"
    assert settings.logging.level == "DEBUG"


def test_unknown_profile_or_missing_file_raises(tmp_path: Path) -> None:
    """Unknown profiles raise ValueError and missing TOML files raise FileNotFoundError."""
    with pytest.raises(ValueError, match="Unknown profile"):
        load_settings(profile="prod")  # type: ignore[arg-type]

    with pytest.raises(FileNotFoundError):
        load_settings(profile="local", config_dir=tmp_path)


def test_privacy_rejects_non_loopback_when_offline() -> None:
    """Non-loopback Ollama URLs are blocked when allow_outbound is false."""
    with pytest.raises(ValidationError, match="loopback"):
        AppSettings(
            privacy={"allow_outbound": False},
            ollama={"base_url": "https://api.example.com:11434"},
        )

    allowed = AppSettings(
        privacy={"allow_outbound": True},
        ollama={"base_url": "https://api.example.com:11434"},
    )
    assert allowed.ollama.base_url == "https://api.example.com:11434"


def test_chunking_and_retrieval_validation() -> None:
    """Chunk overlap and retrieval limits enforce strict invariants."""
    with pytest.raises(ValidationError, match="chunk_overlap"):
        ChunkingSettings(chunk_size=128, chunk_overlap=128)

    with pytest.raises(ValidationError, match="candidate_k"):
        RetrievalSettings(candidate_k=3, top_k=5)
