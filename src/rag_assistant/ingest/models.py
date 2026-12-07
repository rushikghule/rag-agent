"""Data models for parsed documents, chunks, and ingestion manifests (FR-14 / FR-1 / FR-2)."""

from __future__ import annotations

from datetime import date as CalendarDate
from datetime import datetime
from typing import Literal

from pydantic import BaseModel, Field

from rag_assistant.config.index_metadata import DocType, date_to_int

ParserKind = Literal["docling", "fallback"]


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


class DocumentMetaSidecar(BaseModel):
    """Optional `<filename>.meta.json` sidecar defining document date and tags."""

    date: CalendarDate | None = None
    tags: list[str] = Field(default_factory=list)


class DocumentChunk(BaseModel):
    """Deterministic text chunk with source, page, section, date, and tag metadata."""

    chunk_id: str = Field(min_length=1)
    text: str = Field(min_length=1)
    source: str = Field(min_length=1)
    doc_type: DocType
    content_hash: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    section: str | None = None
    chunk_index: int = Field(ge=0)
    has_table: bool = False
    doc_date: CalendarDate | None = None
    doc_date_int: int | None = None
    updated_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)

    @classmethod
    def compute_doc_date_int(cls, doc_date: CalendarDate | None) -> int | None:
        """Convert optional doc_date into YYYYMMDD integer for range filtering."""
        return date_to_int(doc_date) if doc_date is not None else None
