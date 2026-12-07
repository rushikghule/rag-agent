"""Deterministic unit tests for baseline dense retrieval (FR-4 / FR-3)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_assistant.config import IndexCompatibilityError, load_settings
from rag_assistant.ingest import sync_corpus
from rag_assistant.retrieve import DenseRetriever


class _DirectionalEmbedder:
    """Embedder mapping keywords to orthogonal axes for deterministic cosine ranking."""

    model_name = "qwen3-embedding:0.6b"
    dimension = 4

    def _encode(self, text: str) -> list[float]:
        lower = text.lower()
        if "qdrant" in lower:
            return [1.0, 0.0, 0.0, 0.0]
        if "ollama" in lower:
            return [0.0, 1.0, 0.0, 0.0]
        return [0.0, 0.0, 1.0, 0.0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


def _settings(tmp_path: Path) -> object:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": 4},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "dense_kb",
        },
    )


def test_dense_retriever_ranks_matching_chunk_and_applies_threshold(tmp_path: Path) -> None:
    """DenseRetriever returns top-k hits ordered by cosine score and respects threshold."""
    settings = _settings(tmp_path)
    corpus = settings.storage.corpus_dir
    corpus.mkdir(parents=True)
    (corpus / "qdrant.md").write_text(
        "# Vector DB\nQdrant handles hybrid search.", encoding="utf-8"
    )
    (corpus / "ollama.md").write_text("# Runtime\nOllama serves local models.", encoding="utf-8")

    embedder = _DirectionalEmbedder()
    sync_corpus(settings, embedder=embedder)

    retriever = DenseRetriever(settings, embedder=embedder)
    hits = retriever.retrieve("How does Qdrant work?", top_k=2)

    assert len(hits) == 2
    assert hits[0].chunk_id == "qdrant.md#c0000"
    assert hits[0].source == "qdrant.md"
    assert hits[0].score > 0.99

    filtered = retriever.retrieve("How does Qdrant work?", top_k=2, score_threshold=0.5)
    assert [hit.chunk_id for hit in filtered] == ["qdrant.md#c0000"]


def test_dense_retriever_handles_empty_index_and_blocks_incompatible_index(
    tmp_path: Path,
) -> None:
    """Empty collection returns []; incompatible index metadata raises IndexCompatibilityError."""
    settings = _settings(tmp_path)
    embedder = _DirectionalEmbedder()
    retriever = DenseRetriever(settings, embedder=embedder)

    assert retriever.retrieve("anything") == []

    settings.storage.corpus_dir.mkdir(parents=True)
    (settings.storage.corpus_dir / "doc.txt").write_text("Qdrant local.", encoding="utf-8")
    sync_corpus(settings, embedder=embedder)

    mismatched_settings = settings.model_copy(
        update={"chunking": settings.chunking.model_copy(update={"chunk_size": 256})}
    )
    mismatched_retriever = DenseRetriever(mismatched_settings, embedder=embedder)
    with pytest.raises(IndexCompatibilityError, match="chunk_size"):
        mismatched_retriever.retrieve("Qdrant")
