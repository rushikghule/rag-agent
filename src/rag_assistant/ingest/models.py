"""Data models for parsed documents, chunks, and ingestion manifests (FR-14 / FR-1 / FR-2)."""

from __future__ import annotations

import uuid
from datetime import UTC, datetime
from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["pdf", "md", "txt"]
ParserKind = Literal["docling", "fallback"]


def chunk_point_id(chunk_id: str) -> str:
    """Derive a deterministic UUID string for Qdrant from a chunk_id."""
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, chunk_id))


class DocumentParseError(RuntimeError):
    """Raised when a document cannot be parsed by either primary or fallback parser."""


class DocumentSection(BaseModel):
    """Single logical section or page extracted in reading order."""

    text: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    has_table: bool = False


class ParsedDocument(BaseModel):
    """Structured output produced by a document parser."""

    source: str = Field(min_length=1)
    doc_type: DocType
    content_hash: str = Field(min_length=1)
    sections: list[DocumentSection] = Field(min_length=1)
    parser_used: ParserKind
    fallback_reason: str | None = None


class DocumentChunk(BaseModel):
    """Deterministic text chunk with source, page, and section metadata."""

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    doc_type: DocType
    content_hash: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    chunk_index: int = Field(ge=0)
    has_table: bool = False
    updated_at: datetime = Field(default_factory=lambda: datetime.now(UTC))
    tags: list[str] = Field(default_factory=list)
