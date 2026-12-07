"""Deterministic unit tests for sparse vector encoding."""

from __future__ import annotations

from rag_assistant.retrieve import compute_sparse_vector


def test_sparse_vector_is_deterministic_and_sorted() -> None:
    """Identical texts produce identical sorted sparse indices and log-TF weights."""
    idx1, val1 = compute_sparse_vector("Local RAG, local Qdrant! RAG?")
    idx2, val2 = compute_sparse_vector("local rag local qdrant rag")

    assert idx1 == idx2
    assert val1 == val2
    assert idx1 == sorted(idx1)
    assert len(idx1) == len(set(idx1)) == 3
    # Repeated tokens ("local" x2, "rag" x2) get strictly higher log-TF than "qdrant" x1.
    assert max(val1) > min(val1) == 1.0


def test_sparse_vector_empty_text() -> None:
    """Empty or punctuation-only strings produce empty sparse vectors."""
    assert compute_sparse_vector("") == ([], [])
    assert compute_sparse_vector("... --- !!!") == ([], [])
