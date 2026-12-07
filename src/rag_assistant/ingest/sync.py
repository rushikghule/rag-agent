"""Incremental corpus synchronization pipeline (FR-1 / FR-2 / FR-13)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from rag_assistant.config import (
    AppSettings,
    IndexCompatibilityError,
    IndexMetadata,
    IndexMetadataStore,
    assert_index_compatible,
)
from rag_assistant.ingest.chunker import chunk_document
from rag_assistant.ingest.manifest import (
    ManifestEntry,
    ManifestStore,
    compute_file_sha256,
    plan_corpus_sync,
)
from rag_assistant.ingest.parsers import (
    CompositeDocumentParser,
    DocumentParser,
    detect_doc_type,
)
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex, VectorIndex
from rag_assistant.retrieve.sparse import compute_sparse_vector


class DenseEmbedder(Protocol):
    """Protocol for local dense embedding providers."""

    @property
    def model_name(self) -> str:
        """Identifier of the embedding model."""
        ...

    @property
    def dimension(self) -> int:
        """Expected vector dimension produced by ``embed_documents``."""
        ...

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a batch of chunk texts into dense vectors."""
        ...


class SyncReport(BaseModel):
    """Summary of an incremental corpus synchronization run."""

    collection_name: str
    unchanged_files: list[str] = Field(default_factory=list)
    ingested_files: list[str] = Field(default_factory=list)
    deleted_files: list[str] = Field(default_factory=list)
    chunks_upserted: int = 0
    chunks_deleted: int = 0
    total_chunks_indexed: int = 0


def _validate_embedder(embedder: DenseEmbedder, settings: AppSettings) -> None:
    """Prevent using an embedder whose model name or dimension mismatches settings."""
    if embedder.model_name != settings.ollama.embedding_model:
        raise IndexCompatibilityError(
            f"Embedder model '{embedder.model_name}' does not match configured "
            f"'{settings.ollama.embedding_model}'."
        )
    if embedder.dimension != settings.ollama.embedding_dimension:
        raise IndexCompatibilityError(
            f"Embedder dimension {embedder.dimension} does not match configured "
            f"{settings.ollama.embedding_dimension}."
        )


def _ensure_compatible_index(settings: AppSettings, index: VectorIndex) -> None:
    """Validate persisted index metadata or initialize metadata for a new index."""
    meta_store = IndexMetadataStore(
        settings.storage.qdrant_path,
        settings.storage.collection_name,
    )
    existing_meta = meta_store.read()
    if existing_meta is not None:
        assert_index_compatible(existing_meta, settings)
        index.ensure_ready()
        return

    index.ensure_ready()
    meta_store.write(IndexMetadata.from_settings(settings))


def sync_corpus(
    settings: AppSettings,
    *,
    embedder: DenseEmbedder,
    parser: DocumentParser | None = None,
    vector_index: VectorIndex | None = None,
) -> SyncReport:
    """Synchronize corpus_dir with Qdrant and IngestionManifest incrementally."""
    _validate_embedder(embedder, settings)

    index: VectorIndex = vector_index or QdrantVectorIndex(
        qdrant_path=settings.storage.qdrant_path,
        collection_name=settings.storage.collection_name,
        embedding_dimension=settings.ollama.embedding_dimension,
    )
    _ensure_compatible_index(settings, index)

    doc_parser: DocumentParser = parser or CompositeDocumentParser()
    manifest_store = ManifestStore(
        settings.storage.qdrant_path,
        settings.storage.collection_name,
    )
    manifest = manifest_store.read()
    plan = plan_corpus_sync(settings.storage.corpus_dir, manifest)

    chunks_deleted = 0
    chunks_upserted = 0
    ingested_files: list[str] = []

    for deleted_rel in plan.deleted:
        entry = manifest.entries.pop(deleted_rel)
        if entry.chunk_ids:
            index.delete_chunks(entry.chunk_ids)
            chunks_deleted += len(entry.chunk_ids)

    for file_path in plan.to_ingest:
        rel_path = file_path.relative_to(settings.storage.corpus_dir).as_posix()
        sha256 = compute_file_sha256(file_path)
        size_bytes = file_path.stat().st_size
        parsed = doc_parser.parse(file_path, source_name=rel_path, content_hash=sha256)
        chunks = chunk_document(parsed, settings.chunking)

        dense_vectors = embedder.embed_documents([chunk.text for chunk in chunks])
        if len(dense_vectors) != len(chunks):
            raise ValueError(
                f"Embedder returned {len(dense_vectors)} vectors for {len(chunks)} chunks"
            )
        sparse_vectors = [compute_sparse_vector(chunk.text) for chunk in chunks]

        previous = manifest.entries.get(rel_path)
        if previous is not None and previous.chunk_ids:
            index.delete_chunks(previous.chunk_ids)
            chunks_deleted += len(previous.chunk_ids)

        index.upsert_chunks(chunks, dense_vectors, sparse_vectors)
        chunks_upserted += len(chunks)

        new_chunk_ids = [chunk.chunk_id for chunk in chunks]
        manifest.entries[rel_path] = ManifestEntry(
            relative_path=rel_path,
            sha256=sha256,
            size_bytes=size_bytes,
            doc_type=detect_doc_type(file_path),
            parser_used=parsed.parser_used,
            chunk_ids=new_chunk_ids,
        )
        ingested_files.append(rel_path)

    if plan.deleted or plan.to_ingest:
        manifest_store.write(manifest)

    return SyncReport(
        collection_name=settings.storage.collection_name,
        unchanged_files=plan.unchanged,
        ingested_files=ingested_files,
        deleted_files=plan.deleted,
        chunks_upserted=chunks_upserted,
        chunks_deleted=chunks_deleted,
        total_chunks_indexed=index.count(),
    )
