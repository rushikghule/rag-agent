"""Retrieval result models (FR-4 / FR-15)."""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field

from rag_assistant.config.index_metadata import DocType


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
            updated_at=payload.get("updated_at"),
            tags=list(payload.get("tags") or []),
        )
