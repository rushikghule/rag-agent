"""Typed configuration profiles and environment override loading (FR-24)."""

from __future__ import annotations

import os
import tomllib
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlparse

from pydantic import BaseModel, Field, model_validator
from pydantic_settings import BaseSettings, PydanticBaseSettingsSource, SettingsConfigDict

ProfileName = Literal["local", "dev", "eval"]
RetrievalMode = Literal["dense", "keyword", "hybrid"]
RerankerKind = Literal["none", "lexical"]
LogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR"]
AgentMode = Literal["fast", "thorough"]

VALID_PROFILES: tuple[ProfileName, ...] = ("local", "dev", "eval")
LOOPBACK_HOSTS: frozenset[str] = frozenset({"localhost", "127.0.0.1", "::1"})


class PrivacySettings(BaseModel):
    """Privacy controls enforcing offline execution in local profiles."""

    allow_outbound: bool = False


class OllamaSettings(BaseModel):
    """Local Ollama runtime and model parameters."""

    base_url: str = "http://127.0.0.1:11434"
    generator_model: str = "qwen3.5:4b"
    embedding_model: str = "qwen3-embedding:0.6b"
    embedding_dimension: int = Field(default=1024, ge=1)
    temperature: float = Field(default=0.0, ge=0.0, le=2.0)
    seed: int = 42
    think: bool = False
    timeout_seconds: float = Field(default=120.0, gt=0.0)
    # Optional generation limits: cap answer length and context window to cut latency.
    num_predict: int | None = Field(default=None, ge=16)
    num_ctx: int | None = Field(default=None, ge=512)
    # Load generator and embedding models into memory when the API server starts.
    warm_on_startup: bool = False


class ChunkingSettings(BaseModel):
    """Deterministic document chunking parameters."""

    chunk_size: int = Field(default=512, ge=64)
    chunk_overlap: int = Field(default=64, ge=0)

    @model_validator(mode="after")
    def _validate_overlap(self) -> ChunkingSettings:
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be < chunk_size ({self.chunk_size})"
            )
        return self


class RetrievalSettings(BaseModel):
    """Retrieval mode, candidate pool, reranker, and score thresholding."""

    mode: RetrievalMode = "hybrid"
    candidate_k: int = Field(default=20, ge=1)
    top_k: int = Field(default=5, ge=1)
    score_threshold: float = Field(default=0.0, ge=0.0)
    reranker: RerankerKind = "none"

    @model_validator(mode="after")
    def _validate_limits(self) -> RetrievalSettings:
        if self.candidate_k < self.top_k:
            raise ValueError(f"candidate_k ({self.candidate_k}) must be >= top_k ({self.top_k})")
        return self


class StorageSettings(BaseModel):
    """Local storage paths and collection naming."""

    qdrant_path: Path = Path("storage/qdrant")
    corpus_dir: Path = Path("data/corpus")
    collection_name: str = Field(default="knowledge_base", min_length=1)


class LoggingSettings(BaseModel):
    """Structured logging configuration."""

    level: LogLevel = "INFO"


class AgentSettings(BaseModel):
    """Per-query execution budgets and evidence thresholds for LangGraph orchestration."""

    mode: AgentMode = "thorough"
    fast_max_chunks: int = Field(default=3, ge=1)
    fast_relative_score: float = Field(default=0.6, ge=0.0, le=1.0)
    fast_min_overlap: float = Field(default=0.4, ge=0.0, le=1.0)
    max_steps: int = Field(default=12, ge=3)
    max_retries: int = Field(default=2, ge=0)
    timeout_seconds: float = Field(default=180.0, gt=0.0)
    token_budget: int = Field(default=8192, ge=128)
    evidence_score_threshold: float = Field(default=0.0, ge=0.0)
    min_relevant_chunks: int = Field(default=1, ge=1)


class _TomlDictSource(PydanticBaseSettingsSource):
    """Settings source backed by an already-parsed TOML dictionary."""

    def __init__(self, settings_cls: type[BaseSettings], data: dict[str, Any]) -> None:
        super().__init__(settings_cls)
        self._data = data

    def get_field_value(self, field: Any, field_name: str) -> tuple[Any, str, bool]:
        value = self._data.get(field_name)
        return value, field_name, False

    def __call__(self) -> dict[str, Any]:
        return dict(self._data)


class AppSettings(BaseSettings):
    """Top-level validated application configuration."""

    model_config = SettingsConfigDict(
        env_prefix="RAG_",
        env_nested_delimiter="__",
        extra="forbid",
    )

    profile: ProfileName = "local"
    privacy: PrivacySettings = Field(default_factory=PrivacySettings)
    ollama: OllamaSettings = Field(default_factory=OllamaSettings)
    chunking: ChunkingSettings = Field(default_factory=ChunkingSettings)
    retrieval: RetrievalSettings = Field(default_factory=RetrievalSettings)
    storage: StorageSettings = Field(default_factory=StorageSettings)
    logging: LoggingSettings = Field(default_factory=LoggingSettings)
    agent: AgentSettings = Field(default_factory=AgentSettings)

    @model_validator(mode="after")
    def _validate_privacy_boundary(self) -> AppSettings:
        if self.privacy.allow_outbound:
            return self
        parsed = urlparse(self.ollama.base_url)
        host = (parsed.hostname or "").lower()
        if host not in LOOPBACK_HOSTS:
            raise ValueError(
                f"ollama.base_url '{self.ollama.base_url}' must target loopback "
                f"{sorted(LOOPBACK_HOSTS)} when privacy.allow_outbound is false"
            )
        return self


def default_config_dir() -> Path:
    """Resolve the repository's configs directory."""
    package_configs = Path(__file__).resolve().parents[3] / "configs"
    if package_configs.is_dir():
        return package_configs
    return Path.cwd() / "configs"


def load_settings(
    profile: ProfileName | None = None,
    *,
    config_dir: Path | None = None,
    **overrides: Any,
) -> AppSettings:
    """Load settings from ``configs/<profile>.toml`` with ``RAG_*`` env overrides.

    Precedence (highest to lowest):
    1. Explicit ``overrides`` and ``profile`` argument
    2. ``RAG_*`` environment variables (``__`` nested delimiter)
    3. Profile TOML file
    4. Model defaults
    """
    raw_profile = profile or os.getenv("RAG_PROFILE", "local")
    if raw_profile not in VALID_PROFILES:
        raise ValueError(
            f"Unknown profile '{raw_profile}'. Expected one of: {', '.join(VALID_PROFILES)}"
        )
    selected_profile: ProfileName = raw_profile  # type: ignore[assignment]

    resolved_dir = config_dir if config_dir is not None else default_config_dir()
    profile_path = resolved_dir / f"{selected_profile}.toml"
    if not profile_path.is_file():
        raise FileNotFoundError(f"Profile config file not found: {profile_path}")

    with profile_path.open("rb") as fh:
        toml_data = tomllib.load(fh)

    init_data = dict(overrides)
    if profile is not None:
        init_data["profile"] = selected_profile

    class _ConfiguredAppSettings(AppSettings):
        @classmethod
        def settings_customise_sources(
            cls,
            settings_cls: type[BaseSettings],
            init_settings: PydanticBaseSettingsSource,
            env_settings: PydanticBaseSettingsSource,
            dotenv_settings: PydanticBaseSettingsSource,
            file_secret_settings: PydanticBaseSettingsSource,
        ) -> tuple[PydanticBaseSettingsSource, ...]:
            return (
                init_settings,
                env_settings,
                _TomlDictSource(settings_cls, toml_data),
            )

    configured = _ConfiguredAppSettings(**init_data)
    return AppSettings.model_validate(configured.model_dump())
