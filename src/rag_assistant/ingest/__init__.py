"""Document parsing, chunking, and incremental ingestion pipeline."""

from __future__ import annotations

from rag_assistant.config import chunk_point_id, validate_embedder_settings
from rag_assistant.ingest.chunker import chunk_document
from rag_assistant.ingest.embedder import EmbeddingError, OllamaEmbedder
from rag_assistant.ingest.manifest import (
    MANIFEST_SCHEMA_VERSION,
    CorpusPlan,
    IngestionManifest,
    ManifestEntry,
    ManifestStore,
    compute_document_fingerprint,
    compute_file_sha256,
    load_document_sidecar,
    plan_corpus_sync,
    validate_relative_corpus_path,
)
from rag_assistant.ingest.models import (
    DocType,
    DocumentChunk,
    DocumentMetaSidecar,
    DocumentParseError,
    DocumentSection,
    ParsedDocument,
    ParserKind,
)
from rag_assistant.ingest.parsers import (
    CompositeDocumentParser,
    DoclingParser,
    DoclingUnavailableError,
    DocumentParser,
    FallbackParser,
    detect_doc_type,
    scan_supported_files,
)
from rag_assistant.ingest.sync import DenseEmbedder, SyncReport, sync_corpus

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "CompositeDocumentParser",
    "CorpusPlan",
    "DenseEmbedder",
    "DocType",
    "DoclingParser",
    "DoclingUnavailableError",
    "DocumentChunk",
    "DocumentMetaSidecar",
    "DocumentParseError",
    "DocumentParser",
    "DocumentSection",
    "EmbeddingError",
    "FallbackParser",
    "IngestionManifest",
    "ManifestEntry",
    "ManifestStore",
    "OllamaEmbedder",
    "ParsedDocument",
    "ParserKind",
    "SyncReport",
    "chunk_document",
    "chunk_point_id",
    "compute_document_fingerprint",
    "compute_file_sha256",
    "detect_doc_type",
    "load_document_sidecar",
    "plan_corpus_sync",
    "scan_supported_files",
    "sync_corpus",
    "validate_embedder_settings",
    "validate_relative_corpus_path",
]
