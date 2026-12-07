"""Retrieval result and metadata filter models (FR-4 / FR-15 / FR-16)."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

from pydantic import BaseModel, Field, model_validator

from rag_assistant.config.index_metadata import DocType


class MetadataFilter(BaseModel):
    """Structured metadata filters applied during dense, keyword, or hybrid search."""

    sources: list[str] | None = None
    doc_types: list[DocType] | None = None
    date_from: date | None = None
    date_to: date | None = None
    tags: list[str] | None = None

    @model_validator(mode="after")
    def _validate_date_range(self) -> MetadataFilter:
        if self.date_from and self.date_to and self.date_from > self.date_to:
            raise ValueError(f"date_from ({self.date_from}) must be <= date_to ({self.date_to})")
        return self

    def is_empty(self) -> bool:
        """Return True when no filter criteria are active."""
        return not any(
            [
                self.sources,
                self.doc_types,
                self.date_from is not None,
                self.date_to is not None,
                self.tags,
            ]
        )


class RetrievedChunk(BaseModel):
    """Ranked chunk returned by a retriever with score and provenance metadata."""

    chunk_id: str
    text: str
    score: float
    source: str
    doc_type: DocType
    page: int | None = None
    section: str | None = None
    has_table: bool = False
    doc_date: date | None = None
    doc_date_int: int | None = None
    updated_at: datetime | None = None
    tags: list[str] = Field(default_factory=list)

    @classmethod
    def from_payload(cls, payload: dict[str, Any], score: float) -> RetrievedChunk:
        """Construct a RetrievedChunk from a Qdrant point payload and score."""
        return cls(
            chunk_id=str(payload["chunk_id"]),
            text=str(payload["text"]),
            score=float(score),
            source=str(payload["source"]),
            doc_type=payload["doc_type"],
            page=payload.get("page"),
            section=payload.get("section"),
            has_table=bool(payload.get("has_table", False)),
            doc_date=payload.get("doc_date"),
            doc_date_int=payload.get("doc_date_int"),
            updated_at=payload.get("updated_at"),
            tags=list(payload.get("tags") or []),
        )
