"""Deterministic unit tests for FR-18 response schema and citation validation."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from rag_assistant.agent import (
    Citation,
    CitationValidationError,
    RagResponse,
    validate_citations,
)
from rag_assistant.retrieve import RetrievedChunk


def _chunk(
    chunk_id: str = "policy.md#c0000",
    source: str = "policy.md",
    page: int | None = 1,
    text: str = "Local processing keeps all private data on device.",
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=0.9,
        source=source,
        doc_type="md",
        page=page,
    )


def test_rag_response_schema_invariants() -> None:
    """Declined responses require refusal_reason; accepted responses forbid it."""
    with pytest.raises(ValidationError, match="refusal_reason"):
        RagResponse(answer="Cannot answer.", declined=True, refusal_reason=None)

    with pytest.raises(ValidationError, match="non-empty answer"):
        RagResponse(answer="   ", declined=False)

    with pytest.raises(ValidationError, match="refusal_reason=None"):
        RagResponse(answer="ok", declined=False, refusal_reason="oops")


def test_validate_citations_accepts_verbatim_and_whitespace_normalized_excerpts() -> None:
    """Valid citations matching chunk_id, source, page, and excerpt pass."""
    chunk = _chunk(text="Line one\n  line   two of policy.")
    response = RagResponse(
        answer="Policy states line one line two.",
        citations=[
            Citation(
                document="policy.md",
                page=1,
                chunk_id="policy.md#c0000",
                supporting_excerpt="Line one line two of policy.",
            )
        ],
    )

    validated = validate_citations(response, [chunk])
    assert validated == response


def test_validate_citations_rejects_unretrieved_or_fabricated_citations() -> None:
    """Fabricated chunk_id, source, page, excerpt, or missing citations are rejected."""
    chunk = _chunk()

    missing_cites = RagResponse(answer="Claim without citation.", citations=[])
    with pytest.raises(CitationValidationError, match="at least one citation"):
        validate_citations(missing_cites, [chunk])

    bad_id = RagResponse(
        answer="Claim",
        citations=[
            Citation(
                document="policy.md",
                page=1,
                chunk_id="ghost#c9999",
                supporting_excerpt="Local processing",
            )
        ],
    )
    with pytest.raises(CitationValidationError, match="unretrieved chunk_id"):
        validate_citations(bad_id, [chunk])

    bad_doc = RagResponse(
        answer="Claim",
        citations=[
            Citation(
                document="other.md",
                page=1,
                chunk_id="policy.md#c0000",
                supporting_excerpt="Local processing",
            )
        ],
    )
    with pytest.raises(CitationValidationError, match="does not match retrieved chunk source"):
        validate_citations(bad_doc, [chunk])

    bad_page = RagResponse(
        answer="Claim",
        citations=[
            Citation(
                document="policy.md",
                page=99,
                chunk_id="policy.md#c0000",
                supporting_excerpt="Local processing",
            )
        ],
    )
    with pytest.raises(CitationValidationError, match="page 99"):
        validate_citations(bad_page, [chunk])

    bad_excerpt = RagResponse(
        answer="Claim",
        citations=[
            Citation(
                document="policy.md",
                page=1,
                chunk_id="policy.md#c0000",
                supporting_excerpt="Uploaded to cloud servers.",
            )
        ],
    )
    with pytest.raises(CitationValidationError, match="not found in retrieved chunk text"):
        validate_citations(bad_excerpt, [chunk])
