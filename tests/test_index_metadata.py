"""Tests for index metadata persistence, compatibility checks, and reindexing (FR-24 / FR-3)."""

from __future__ import annotations

from pathlib import Path

import pytest
from qdrant_client import QdrantClient

from rag_assistant.config import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    IndexCompatibilityError,
    IndexMetadata,
    IndexMetadataStore,
    assert_index_compatible,
    load_settings,
    reindex_collection,
)


def _settings_with_tmp_storage(tmp_path: Path) -> object:
    return load_settings(
        profile="local",
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "test_kb",
        },
    )


def test_index_metadata_store_round_trip(tmp_path: Path) -> None:
    """IndexMetadata persists atomically and round-trips cleanly."""
    settings = _settings_with_tmp_storage(tmp_path)
    store = IndexMetadataStore(settings.storage.qdrant_path, settings.storage.collection_name)

    assert store.exists() is False
    assert store.read() is None

    meta = IndexMetadata.from_settings(settings)
    written_path = store.write(meta)

    assert written_path.is_file()
    assert store.exists() is True
    loaded = store.read()
    assert loaded == meta

    store.delete()
    assert store.exists() is False


def test_assert_index_compatible_detects_mismatches(tmp_path: Path) -> None:
    """Mismatched embedding model, dimension, or chunking raises IndexCompatibilityError."""
    settings = _settings_with_tmp_storage(tmp_path)
    existing = IndexMetadata.from_settings(settings)

    assert_index_compatible(existing, settings)

    changed_model = settings.model_copy(
        update={
            "ollama": settings.ollama.model_copy(update={"embedding_model": "embeddinggemma"}),
        }
    )
    with pytest.raises(IndexCompatibilityError, match="embedding_model"):
        assert_index_compatible(existing, changed_model)

    changed_dim = settings.model_copy(
        update={
            "ollama": settings.ollama.model_copy(update={"embedding_dimension": 768}),
        }
    )
    with pytest.raises(IndexCompatibilityError, match="embedding_dimension"):
        assert_index_compatible(existing, changed_dim)

    changed_chunk = settings.model_copy(
        update={
            "chunking": settings.chunking.model_copy(update={"chunk_size": 256}),
        }
    )
    with pytest.raises(IndexCompatibilityError, match="chunk_size"):
        assert_index_compatible(existing, changed_chunk)


def test_reindex_collection_recreates_hybrid_collection_and_metadata(tmp_path: Path) -> None:
    """reindex_collection builds a fresh Qdrant hybrid collection and updates metadata."""
    settings = _settings_with_tmp_storage(tmp_path)
    metadata = reindex_collection(settings)

    store = IndexMetadataStore(settings.storage.qdrant_path, settings.storage.collection_name)
    assert store.read() == metadata

    client = QdrantClient(path=str(settings.storage.qdrant_path))
    try:
        assert client.collection_exists(collection_name="test_kb")
        info = client.get_collection(collection_name="test_kb")
        dense_params = info.config.params.vectors
        sparse_params = info.config.params.sparse_vectors
        assert isinstance(dense_params, dict)
        assert dense_params[DENSE_VECTOR_NAME].size == 1024
        assert sparse_params is not None
        assert SPARSE_VECTOR_NAME in sparse_params
    finally:
        client.close()

    # Reindexing with new dimension replaces the collection cleanly.
    updated_settings = settings.model_copy(
        update={
            "ollama": settings.ollama.model_copy(update={"embedding_dimension": 512}),
        }
    )
    updated_meta = reindex_collection(updated_settings)
    assert updated_meta.embedding_dimension == 512
    assert store.read() == updated_meta

    client = QdrantClient(path=str(settings.storage.qdrant_path))
    try:
        info = client.get_collection(collection_name="test_kb")
        dense_params = info.config.params.vectors
        assert isinstance(dense_params, dict)
        assert dense_params[DENSE_VECTOR_NAME].size == 512
    finally:
        client.close()
