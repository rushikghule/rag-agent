"""Deterministic unit tests for optional chunk reranking (FR-4 / Phase 3)."""

from __future__ import annotations

import pytest

from rag_assistant.retrieve import (
    LexicalOverlapReranker,
    RetrievedChunk,
    build_reranker,
)


def _chunk(chunk_id: str, text: str, score: float) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source="doc.md",
        doc_type="md",
    )


def test_build_reranker_modes() -> None:
    """build_reranker returns None for 'none' and LexicalOverlapReranker for 'lexical'."""
    assert build_reranker("none") is None
    assert isinstance(build_reranker("lexical"), LexicalOverlapReranker)


def test_lexical_overlap_reranker_promotes_phrase_and_term_coverage() -> None:
    """Chunks covering more query terms and exact phrase outrank weaker lexical matches."""
    chunks = [
        _chunk("c1", "General database architecture notes.", score=0.95),
        _chunk("c2", "Hybrid RRF search fuses dense and sparse rankings.", score=0.90),
        _chunk("c3", "Dense vector index configuration.", score=0.50),
    ]

    reranked = LexicalOverlapReranker().rerank("hybrid RRF search", chunks, top_k=2)

    assert len(reranked) == 2
    assert reranked[0].chunk_id == "c2"
    assert reranked[0].score > reranked[1].score

    with pytest.raises(ValueError, match="top_k"):
        LexicalOverlapReranker().rerank("query", chunks, top_k=0)
