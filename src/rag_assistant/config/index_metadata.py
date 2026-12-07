"""Index metadata persistence, compatibility checks, and reindexing (FR-24 / FR-3)."""

from __future__ import annotations

import os
import uuid
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field
from qdrant_client import QdrantClient, models

from rag_assistant.config.settings import AppSettings

DocType = Literal["pdf", "md", "txt"]
DENSE_VECTOR_NAME = "dense"
SPARSE_VECTOR_NAME = "sparse"
INDEX_SCHEMA_VERSION = 1


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID string for Qdrant from a chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


def date_to_int(value: date) -> int:
    """Convert a calendar date into a sortable YYYYMMDD integer."""
    return value.year * 10000 + value.month * 100 + value.day


def validate_embedder_settings(
    *,
    model_name: str,
    dimension: int,
    settings: AppSettings,
) -> None:
    """Refuse an embedder whose model name or dimension conflicts with active settings."""
    if model_name != settings.ollama.embedding_model:
        raise IndexCompatibilityError(
            f"Embedder model '{model_name}' does not match configured "
            f"'{settings.ollama.embedding_model}'."
        )
    if dimension != settings.ollama.embedding_dimension:
        raise IndexCompatibilityError(
            f"Embedder dimension {dimension} does not match configured "
            f"{settings.ollama.embedding_dimension}."
        )


class IndexCompatibilityError(ValueError):
    """Raised when existing index metadata conflicts with active configuration."""


class IndexMetadata(BaseModel):
    """Metadata describing the embedding model and chunking used to build an index."""

    schema_version: int = INDEX_SCHEMA_VERSION
    collection_name: str
    embedding_model: str
    embedding_dimension: int = Field(ge=1)
    chunk_size: int = Field(ge=64)
    chunk_overlap: int = Field(ge=0)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))

    @classmethod
    def from_settings(cls, settings: AppSettings) -> IndexMetadata:
        """Build IndexMetadata matching the active application settings."""
        return cls(
            collection_name=settings.storage.collection_name,
            embedding_model=settings.ollama.embedding_model,
            embedding_dimension=settings.ollama.embedding_dimension,
            chunk_size=settings.chunking.chunk_size,
            chunk_overlap=settings.chunking.chunk_overlap,
        )


class IndexMetadataStore:
    """Atomic JSON store for per-collection index metadata."""

    def __init__(self, qdrant_path: Path, collection_name: str) -> None:
        self._qdrant_path = qdrant_path
        self._collection_name = collection_name
        self._path = qdrant_path / f"{collection_name}.metadata.json"

    @property
    def path(self) -> Path:
        """Return the metadata JSON file path."""
        return self._path

    def exists(self) -> bool:
        """Return True if metadata file exists on disk."""
        return self._path.is_file()

    def read(self) -> IndexMetadata | None:
        """Read IndexMetadata from disk, or return None if absent."""
        if not self._path.is_file():
            return None
        return IndexMetadata.model_validate_json(self._path.read_text(encoding="utf-8"))

    def write(self, metadata: IndexMetadata) -> Path:
        """Atomically persist IndexMetadata to disk."""
        self._qdrant_path.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".metadata.json.tmp")
        tmp_path.write_text(metadata.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self._path)
        return self._path

    def delete(self) -> None:
        """Remove metadata file if present."""
        if self._path.is_file():
            self._path.unlink()


def assert_index_compatible(existing: IndexMetadata, settings: AppSettings) -> None:
    """Ensure an existing index matches active embedding and chunking settings."""
    comparisons = (
        ("collection_name", existing.collection_name, settings.storage.collection_name),
        ("embedding_model", existing.embedding_model, settings.ollama.embedding_model),
        (
            "embedding_dimension",
            existing.embedding_dimension,
            settings.ollama.embedding_dimension,
        ),
        ("chunk_size", existing.chunk_size, settings.chunking.chunk_size),
        ("chunk_overlap", existing.chunk_overlap, settings.chunking.chunk_overlap),
    )
    mismatches = [
        f"{field}: index={old!r} != config={new!r}" for field, old, new in comparisons if old != new
    ]
    if mismatches:
        joined = "; ".join(mismatches)
        raise IndexCompatibilityError(
            f"Incompatible index metadata ({joined}). "
            f"Run `rag-assistant reindex --profile {settings.profile}` to rebuild."
        )


def reindex_collection(settings: AppSettings) -> IndexMetadata:
    """Recreate the embedded Qdrant hybrid collection and persist fresh IndexMetadata."""
    qdrant_path = settings.storage.qdrant_path
    collection_name = settings.storage.collection_name
    qdrant_path.mkdir(parents=True, exist_ok=True)

    client = QdrantClient(path=str(qdrant_path))
    try:
        if client.collection_exists(collection_name=collection_name):
            client.delete_collection(collection_name=collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                DENSE_VECTOR_NAME: models.VectorParams(
                    size=settings.ollama.embedding_dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                SPARSE_VECTOR_NAME: models.SparseVectorParams(),
            },
        )
    finally:
        client.close()

    metadata = IndexMetadata.from_settings(settings)
    IndexMetadataStore(qdrant_path, collection_name).write(metadata)
    return metadata
