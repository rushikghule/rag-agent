"""Configuration profiles and index metadata management."""

from __future__ import annotations

from rag_assistant.config.index_metadata import (
    DENSE_VECTOR_NAME,
    INDEX_SCHEMA_VERSION,
    SPARSE_VECTOR_NAME,
    IndexCompatibilityError,
    IndexMetadata,
    IndexMetadataStore,
    assert_index_compatible,
    reindex_collection,
)
from rag_assistant.config.settings import (
    VALID_PROFILES,
    AppSettings,
    ChunkingSettings,
    LoggingSettings,
    OllamaSettings,
    PrivacySettings,
    ProfileName,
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
    "IndexCompatibilityError",
    "IndexMetadata",
    "IndexMetadataStore",
    "LoggingSettings",
    "OllamaSettings",
    "PrivacySettings",
    "ProfileName",
    "RetrievalMode",
    "RetrievalSettings",
    "StorageSettings",
    "assert_index_compatible",
    "default_config_dir",
    "load_settings",
    "reindex_collection",
]
