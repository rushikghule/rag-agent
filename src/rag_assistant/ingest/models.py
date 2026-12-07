"""Data models for parsed documents and ingestion manifests (FR-14 / FR-1)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

DocType = Literal["pdf", "md", "txt"]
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
