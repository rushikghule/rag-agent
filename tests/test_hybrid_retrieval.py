"""Deterministic tests for dense, keyword, and hybrid RRF retrieval (FR-4 / FR-15)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from rag_assistant.config import load_settings
from rag_assistant.ingest import sync_corpus
from rag_assistant.retrieve import QdrantRetriever


class _HybridTestEmbedder:
    """Deterministic embedder assigning semantic axes while testing sparse vs dense."""

    model_name = "qwen3-embedding:0.6b"
    dimension = 4

    def __init__(self) -> None:
        self.query_calls = 0

    def _encode_doc(self, text: str) -> list[float]:
        lower = text.lower()
        if "semantic-only" in lower:
            return [1.0, 0.0, 0.0, 0.0]
        if "hybrid-target" in lower:
            return [0.9, 0.1, 0.0, 0.0]
        if "keyword-only" in lower:
            return [-1.0, 0.0, 0.0, 0.0]
        return [0.0, 0.0, 0.0, 1.0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode_doc(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        self.query_calls += 1
        return [1.0, 0.0, 0.0, 0.0]


def _settings(tmp_path: Path, *, mode: str = "hybrid", reranker: str = "none") -> object:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": 4},
        retrieval={
            "mode": mode,
            "candidate_k": 2,
            "top_k": 2,
            "score_threshold": 0.0,
            "reranker": reranker,
        },
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "hybrid_kb",
        },
    )


def _seed_corpus(corpus_dir: Path) -> None:
    corpus_dir.mkdir(parents=True)
    (corpus_dir / "dense.md").write_text(
        "semantic-only document discussing conceptual retrieval.",
        encoding="utf-8",
    )
    (corpus_dir / "sparse.md").write_text(
        "keyword-only document mentioning exact_needle_code twice: exact_needle_code.",
        encoding="utf-8",
    )
    (corpus_dir / "hybrid.md").write_text(
        "hybrid-target document containing exact_needle_code and semantic meaning.",
        encoding="utf-8",
    )
    (corpus_dir / "noise.md").write_text("Unrelated filler text.", encoding="utf-8")


def test_keyword_dense_and_hybrid_modes(tmp_path: Path) -> None:
    """Keyword, dense, and hybrid RRF modes produce distinct expected rankings."""
    settings = _settings(tmp_path)
    _seed_corpus(settings.storage.corpus_dir)

    embedder = _HybridTestEmbedder()
    sync_corpus(settings, embedder=embedder)

    # Keyword mode works even without calling embed_query (and even with embedder=None).
    kw_retriever = QdrantRetriever(settings, embedder=None, default_mode="keyword")
    kw_hits = kw_retriever.retrieve("exact_needle_code", top_k=2)
    assert kw_hits[0].source == "sparse.md"
    assert {h.source for h in kw_hits} == {"sparse.md", "hybrid.md"}

    # Dense mode ranks semantic-only first and ignores sparse match.
    retriever = QdrantRetriever(settings, embedder=embedder)
    dense_hits = retriever.retrieve("exact_needle_code", mode="dense", top_k=2)
    assert [h.source for h in dense_hits] == ["dense.md", "hybrid.md"]
    assert embedder.query_calls == 1

    # Hybrid RRF fuses dense + sparse prefetches so hybrid.md wins #1.
    hybrid_hits = retriever.retrieve("exact_needle_code", mode="hybrid", candidate_k=2, top_k=3)
    assert hybrid_hits[0].source == "hybrid.md"
    assert embedder.query_calls == 2


def test_hybrid_retriever_with_lexical_reranker_and_threshold(tmp_path: Path) -> None:
    """Configured lexical reranker fetches candidate_k, reranks to top_k, and filters threshold."""
    settings = _settings(tmp_path, mode="hybrid", reranker="lexical")
    _seed_corpus(settings.storage.corpus_dir)

    embedder = _HybridTestEmbedder()
    sync_corpus(settings, embedder=embedder)

    retriever = QdrantRetriever(settings, embedder=embedder)
    unfiltered = retriever.retrieve(
        "hybrid exact_needle_code",
        candidate_k=4,
        top_k=2,
        score_threshold=0.0,
    )
    assert len(unfiltered) == 2
    assert unfiltered[0].source == "hybrid.md"

    filtered = retriever.retrieve(
        "hybrid exact_needle_code",
        candidate_k=4,
        top_k=2,
        score_threshold=0.7,
    )
    assert [hit.source for hit in filtered] == ["hybrid.md"]
    assert filtered[0].score >= 0.7
