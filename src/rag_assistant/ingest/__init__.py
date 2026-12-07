"""Document parsing, chunking, and incremental ingestion pipeline."""

from __future__ import annotations

from rag_assistant.ingest.manifest import (
    MANIFEST_SCHEMA_VERSION,
    CorpusPlan,
    IngestionManifest,
    ManifestEntry,
    ManifestStore,
    compute_file_sha256,
    plan_corpus_sync,
)
from rag_assistant.ingest.models import (
    DocType,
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

__all__ = [
    "MANIFEST_SCHEMA_VERSION",
    "CompositeDocumentParser",
    "CorpusPlan",
    "DocType",
    "DoclingParser",
    "DoclingUnavailableError",
    "DocumentParseError",
    "DocumentParser",
    "DocumentSection",
    "FallbackParser",
    "IngestionManifest",
    "ManifestEntry",
    "ManifestStore",
    "ParsedDocument",
    "ParserKind",
    "compute_file_sha256",
    "detect_doc_type",
    "plan_corpus_sync",
    "scan_supported_files",
]
