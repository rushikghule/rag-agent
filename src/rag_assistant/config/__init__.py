"""Configuration profiles and index metadata management."""

from __future__ import annotations

from rag_assistant.config.index_metadata import (
    DENSE_VECTOR_NAME,
    INDEX_SCHEMA_VERSION,
    SPARSE_VECTOR_NAME,
    DocType,
    IndexCompatibilityError,
    IndexMetadata,
    IndexMetadataStore,
    assert_index_compatible,
    chunk_point_id,
    reindex_collection,
    validate_embedder_settings,
)
from rag_assistant.config.settings import (
    VALID_PROFILES,
    AppSettings,
    ChunkingSettings,
    LoggingSettings,
    OllamaSettings,
    PrivacySettings,
    ProfileName,
    RerankerKind,
    RetrievalMode,
    RetrievalSettings,
    StorageSettings,
    default_config_dir,
    load_settings,
)

__all__ = [
    "DENSE_VECTOR_NAME",
    "INDEX_SCHEMA_VERSION",
    "SPARSE_VECTOR_NAME",
    "VALID_PROFILES",
    "AppSettings",
    "ChunkingSettings",
    "DocType",
    "IndexCompatibilityError",
    "IndexMetadata",
    "IndexMetadataStore",
    "LoggingSettings",
    "OllamaSettings",
    "PrivacySettings",
    "ProfileName",
    "RerankerKind",
    "RetrievalMode",
    "RetrievalSettings",
    "StorageSettings",
    "assert_index_compatible",
    "chunk_point_id",
    "default_config_dir",
    "load_settings",
    "reindex_collection",
    "validate_embedder_settings",
]
