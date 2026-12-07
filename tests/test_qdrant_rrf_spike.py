"""Deterministic acceptance tests for the embedded Qdrant RRF spike (Spec 00)."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.retrieve.qdrant_spike import SpikeDocument, run_embedded_rrf_spike


def _sample_documents() -> list[SpikeDocument]:
    """Create a deterministic corpus separating dense-only, sparse-only, and hybrid winners."""
    return [
        SpikeDocument(
            chunk_id="doc-dense-only#0",
            text="Semantic similarity without keyword match.",
            dense_vector=[1.0, 0.0, 0.0],
            sparse_indices=[99],
            sparse_values=[1.0],
            metadata={"source": "dense.md", "page": 1, "section": "intro"},
        ),
        SpikeDocument(
            chunk_id="doc-sparse-only#0",
            text="Exact keyword match without dense alignment.",
            dense_vector=[-1.0, 0.0, 0.0],
            sparse_indices=[1, 2],
            sparse_values=[3.0, 2.0],
            metadata={"source": "sparse.md", "page": 2, "section": "terms"},
        ),
        SpikeDocument(
            chunk_id="doc-hybrid-winner#0",
            text="Matches both dense semantic intent and sparse keywords.",
            dense_vector=[0.9, 0.1, 0.0],
            sparse_indices=[1, 2],
            sparse_values=[2.5, 1.5],
            metadata={"source": "hybrid.md", "page": 3, "section": "core"},
        ),
        SpikeDocument(
            chunk_id="doc-irrelevant#0",
            text="Unrelated content.",
            dense_vector=[0.0, 0.0, 1.0],
            sparse_indices=[50],
            sparse_values=[1.0],
            metadata={"source": "other.md", "page": 4, "section": "misc"},
        ),
    ]


def test_embedded_rrf_spike_in_memory_fuses_dense_and_sparse() -> None:
    """A document ranked high in both dense and sparse sub-queries wins under RRF."""
    hits = run_embedded_rrf_spike(
        documents=_sample_documents(),
        query_dense=[1.0, 0.0, 0.0],
        query_sparse_indices=[1, 2],
        query_sparse_values=[1.0, 1.0],
        candidate_k=2,
        top_k=3,
    )

    assert len(hits) == 3
    assert hits[0].chunk_id == "doc-hybrid-winner#0"
    assert hits[0].metadata == {"source": "hybrid.md", "page": 3, "section": "core"}
    assert hits[0].score > hits[1].score
    assert {hit.chunk_id for hit in hits} == {
        "doc-hybrid-winner#0",
        "doc-dense-only#0",
        "doc-sparse-only#0",
    }


def test_embedded_rrf_spike_disk_persistence(tmp_path: Path) -> None:
    """Disk-backed embedded Qdrant preserves hybrid RRF query results across client reopen."""
    storage_dir = tmp_path / "qdrant_local"
    hits = run_embedded_rrf_spike(
        documents=_sample_documents(),
        query_dense=[1.0, 0.0, 0.0],
        query_sparse_indices=[1, 2],
        query_sparse_values=[1.0, 1.0],
        storage_path=storage_dir,
        candidate_k=2,
        top_k=2,
    )

    assert storage_dir.exists()
    assert len(hits) == 2
    assert hits[0].chunk_id == "doc-hybrid-winner#0"


def test_embedded_rrf_spike_validates_inputs() -> None:
    """Invalid dimensions, empty docs, sparse mismatches, and bad limits raise ValueError."""
    doc = SpikeDocument(
        chunk_id="c1",
        text="hello",
        dense_vector=[1.0, 0.0],
        sparse_indices=[1],
        sparse_values=[1.0],
    )

    with pytest.raises(ValueError, match="empty"):
        run_embedded_rrf_spike([], [1.0, 0.0], [1], [1.0])

    with pytest.raises(ValueError, match="query_dense dimension"):
        run_embedded_rrf_spike([doc], [1.0, 0.0, 0.0], [1], [1.0])

    with pytest.raises(ValueError, match="equal length"):
        run_embedded_rrf_spike([doc], [1.0, 0.0], [1, 2], [1.0])

    with pytest.raises(ValueError, match="top_k"):
        run_embedded_rrf_spike([doc], [1.0, 0.0], [1], [1.0], top_k=0)

    bad_dim_doc = SpikeDocument(
        chunk_id="c2",
        text="bad",
        dense_vector=[1.0],
        sparse_indices=[1],
        sparse_values=[1.0],
    )
    with pytest.raises(ValueError, match="dense dimension"):
        run_embedded_rrf_spike([doc, bad_dim_doc], [1.0, 0.0], [1], [1.0])
