"""Validated response schema and citation-grounding verification (FR-18)."""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, Field, model_validator

from rag_assistant.retrieve.models import RetrievedChunk


class CitationValidationError(ValueError):
    """Raised when one or more citations fail grounding checks against retrieved chunks."""


class Citation(BaseModel):
    """Grounded provenance reference pointing to a retrieved chunk."""

    document: str = Field(min_length=1)
    page: int | None = Field(default=None, ge=1)
    chunk_id: str = Field(min_length=1)
    supporting_excerpt: str = Field(min_length=1)


class RagResponse(BaseModel):
    """Validated final response contract returned by baseline and agentic RAG paths."""

    answer: str
    citations: list[Citation] = Field(default_factory=list)
    declined: bool = False
    refusal_reason: str | None = None

    @model_validator(mode="after")
    def _validate_consistency(self) -> RagResponse:
        if self.declined:
            if not (self.refusal_reason and self.refusal_reason.strip()):
                raise ValueError("declined responses must specify a non-empty refusal_reason")
            return self

        if not self.answer.strip():
            raise ValueError("non-declined responses must provide a non-empty answer")
        if self.refusal_reason is not None:
            raise ValueError("non-declined responses must have refusal_reason=None")
        return self


def _normalize_ws(text: str) -> str:
    """Collapse arbitrary whitespace runs to single spaces for resilient substring checks."""
    return " ".join(text.split())


def validate_citations(
    response: RagResponse,
    retrieved_chunks: Sequence[RetrievedChunk],
    *,
    require_citations: bool = True,
) -> RagResponse:
    """Reject responses whose citations reference unretrieved chunks or fabricated excerpts."""
    if response.declined:
        return response

    if require_citations and not response.citations:
        raise CitationValidationError(
            "Non-declined grounded response must include at least one citation."
        )

    chunks_by_id = {chunk.chunk_id: chunk for chunk in retrieved_chunks}

    for idx, citation in enumerate(response.citations):
        chunk = chunks_by_id.get(citation.chunk_id)
        if chunk is None:
            raise CitationValidationError(
                f"Citation[{idx}] references unretrieved chunk_id '{citation.chunk_id}'."
            )
        if citation.document != chunk.source:
            raise CitationValidationError(
                f"Citation[{idx}] document '{citation.document}' does not match "
                f"retrieved chunk source '{chunk.source}'."
            )
        if citation.page is not None and chunk.page is not None and citation.page != chunk.page:
            raise CitationValidationError(
                f"Citation[{idx}] page {citation.page} does not match chunk page {chunk.page}."
            )
        normalized_excerpt = _normalize_ws(citation.supporting_excerpt)
        if not normalized_excerpt:
            raise CitationValidationError(f"Citation[{idx}] supporting_excerpt is empty.")
        if normalized_excerpt not in _normalize_ws(chunk.text):
            raise CitationValidationError(
                f"Citation[{idx}] supporting_excerpt for '{citation.chunk_id}' "
                "was not found in retrieved chunk text."
            )

    return response
