"""SHA-256 content hashing and atomic ingestion manifest store (FR-1 / FR-13)."""

from __future__ import annotations

import hashlib
import os
from datetime import UTC, datetime
from pathlib import Path

from pydantic import BaseModel, Field

from rag_assistant.ingest.models import DocType, ParserKind
from rag_assistant.ingest.parsers import scan_supported_files

MANIFEST_SCHEMA_VERSION = 1
_HASH_CHUNK_BYTES = 65536


def compute_file_sha256(path: Path) -> str:
    """Compute lowercase hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        while chunk := fh.read(_HASH_CHUNK_BYTES):
            digest.update(chunk)
    return digest.hexdigest()


class ManifestEntry(BaseModel):
    """Recorded ingestion state for a single corpus document."""

    relative_path: str
    sha256: str
    size_bytes: int = Field(ge=0)
    doc_type: DocType
    parser_used: ParserKind
    chunk_ids: list[str] = Field(default_factory=list)
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class IngestionManifest(BaseModel):
    """Per-collection mapping of relative corpus paths to ManifestEntry records."""

    schema_version: int = MANIFEST_SCHEMA_VERSION
    collection_name: str
    entries: dict[str, ManifestEntry] = Field(default_factory=dict)


class CorpusPlan(BaseModel):
    """Deterministic sync plan partitioning corpus files into unchanged, ingest, and deleted."""

    unchanged: list[str] = Field(default_factory=list)
    to_ingest: list[Path] = Field(default_factory=list)
    deleted: list[str] = Field(default_factory=list)


class ManifestStore:
    """Atomic JSON persistence for IngestionManifest."""

    def __init__(self, qdrant_path: Path, collection_name: str) -> None:
        self._qdrant_path = qdrant_path
        self._collection_name = collection_name
        self._path = qdrant_path / f"{collection_name}.manifest.json"

    @property
    def path(self) -> Path:
        """Return manifest file path."""
        return self._path

    def read(self) -> IngestionManifest:
        """Load manifest from disk, or return an empty manifest if absent."""
        if not self._path.is_file():
            return IngestionManifest(collection_name=self._collection_name)
        return IngestionManifest.model_validate_json(self._path.read_text(encoding="utf-8"))

    def write(self, manifest: IngestionManifest) -> Path:
        """Atomically persist manifest JSON to disk."""
        self._qdrant_path.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".manifest.json.tmp")
        tmp_path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self._path)
        return self._path

    def delete(self) -> None:
        """Delete manifest file if present."""
        if self._path.is_file():
            self._path.unlink()


def plan_corpus_sync(corpus_dir: Path, manifest: IngestionManifest) -> CorpusPlan:
    """Compare files on disk against ``manifest`` using SHA-256 content hashes."""
    files = scan_supported_files(corpus_dir)
    seen_paths: set[str] = set()
    unchanged: list[str] = []
    to_ingest: list[Path] = []

    for file_path in files:
        rel_path = file_path.relative_to(corpus_dir).as_posix()
        seen_paths.add(rel_path)
        file_hash = compute_file_sha256(file_path)
        existing = manifest.entries.get(rel_path)
        if existing is not None and existing.sha256 == file_hash:
            unchanged.append(rel_path)
        else:
            to_ingest.append(file_path)

    deleted = sorted(path for path in manifest.entries if path not in seen_paths)
    return CorpusPlan(unchanged=unchanged, to_ingest=to_ingest, deleted=deleted)
