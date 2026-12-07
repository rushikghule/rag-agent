"""Integration tests for incremental corpus sync with embedded Qdrant (FR-1 / FR-2 / FR-13)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest

from rag_assistant.config import IndexCompatibilityError, load_settings
from rag_assistant.ingest import ManifestStore, sync_corpus
from rag_assistant.retrieve import QdrantVectorIndex


class _FakeEmbedder:
    """Deterministic offline embedder counting calls for deduplication verification."""

    def __init__(self, model_name: str = "qwen3-embedding:0.6b", dimension: int = 8) -> None:
        self._model_name = model_name
        self._dimension = dimension
        self.calls: list[list[str]] = []

    @property
    def model_name(self) -> str:
        return self._model_name

    @property
    def dimension(self) -> int:
        return self._dimension

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for text in texts:
            vec = [0.0] * self._dimension
            vec[0] = float(len(text))
            vec[1] = 1.0
            vectors.append(vec)
        return vectors


def _test_settings(tmp_path: Path, *, chunk_size: int = 120) -> object:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": 8},
        chunking={"chunk_size": chunk_size, "chunk_overlap": 20},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "sync_kb",
        },
    )


def test_sync_corpus_handles_add_noop_modify_and_delete(tmp_path: Path) -> None:
    """Sync skips unchanged files, updates modified ones, and removes deleted vectors."""
    settings = _test_settings(tmp_path)
    corpus = settings.storage.corpus_dir
    corpus.mkdir(parents=True)

    (corpus / "alpha.md").write_text("# Alpha\nFirst version of alpha.", encoding="utf-8")
    (corpus / "beta.txt").write_text(
        " ".join(f"Beta sentence {i}." for i in range(15)),
        encoding="utf-8",
    )

    embedder = _FakeEmbedder()
    index = QdrantVectorIndex(
        settings.storage.qdrant_path,
        settings.storage.collection_name,
        settings.ollama.embedding_dimension,
    )

    # 1. Initial sync ingests both files.
    report1 = sync_corpus(settings, embedder=embedder, vector_index=index)
    assert report1.ingested_files == ["alpha.md", "beta.txt"]
    assert report1.unchanged_files == []
    assert report1.deleted_files == []
    assert report1.chunks_upserted == index.count()
    assert len(embedder.calls) == 2

    initial_chunk_ids = set(index.list_chunk_ids())
    assert any(cid.startswith("alpha.md#c") for cid in initial_chunk_ids)
    assert any(cid.startswith("beta.txt#c") for cid in initial_chunk_ids)

    # 2. Second run with unchanged files does zero re-embedding.
    embedder.calls.clear()
    report2 = sync_corpus(settings, embedder=embedder, vector_index=index)
    assert report2.unchanged_files == ["alpha.md", "beta.txt"]
    assert report2.ingested_files == []
    assert report2.chunks_upserted == 0
    assert embedder.calls == []

    # 3. Modify beta.txt (shorter -> fewer chunks) and delete alpha.md.
    (corpus / "alpha.md").unlink()
    (corpus / "beta.txt").write_text("Beta shortened.", encoding="utf-8")

    report3 = sync_corpus(settings, embedder=embedder, vector_index=index)
    assert report3.deleted_files == ["alpha.md"]
    assert report3.ingested_files == ["beta.txt"]
    assert report3.chunks_upserted == 1
    assert report3.total_chunks_indexed == 1
    assert index.list_chunk_ids() == ["beta.txt#c0000"]

    manifest = ManifestStore(settings.storage.qdrant_path, "sync_kb").read()
    assert list(manifest.entries.keys()) == ["beta.txt"]


def test_sync_corpus_rejects_incompatible_embedder_or_chunk_settings(tmp_path: Path) -> None:
    """Model mismatch or changed chunking settings raise IndexCompatibilityError."""
    settings = _test_settings(tmp_path, chunk_size=120)
    settings.storage.corpus_dir.mkdir(parents=True)
    (settings.storage.corpus_dir / "doc.txt").write_text("Some content.", encoding="utf-8")

    sync_corpus(settings, embedder=_FakeEmbedder())

    wrong_model_embedder = _FakeEmbedder(model_name="other-model")
    with pytest.raises(IndexCompatibilityError, match="Embedder model"):
        sync_corpus(settings, embedder=wrong_model_embedder)

    changed_chunk_settings = _test_settings(tmp_path, chunk_size=200)
    with pytest.raises(IndexCompatibilityError, match="chunk_size"):
        sync_corpus(changed_chunk_settings, embedder=_FakeEmbedder())
