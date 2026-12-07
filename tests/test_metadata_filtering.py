"""Deterministic tests for FR-16 metadata filtering and sidecar sync."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date
from pathlib import Path

import pytest
from pydantic import ValidationError

from rag_assistant.config import load_settings
from rag_assistant.ingest import sync_corpus
from rag_assistant.retrieve import MetadataFilter, QdrantRetriever


class _UniformEmbedder:
    """Embedder giving identical vectors so ranking relies cleanly on metadata filters/text."""

    model_name = "qwen3-embedding:0.6b"
    dimension = 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


def _settings(tmp_path: Path) -> object:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": 4},
        retrieval={"mode": "hybrid", "candidate_k": 5, "top_k": 5, "score_threshold": 0.0},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "filter_kb",
        },
    )


def test_metadata_filter_validates_date_range() -> None:
    """MetadataFilter rejects date_from > date_to."""
    with pytest.raises(ValidationError, match="date_from"):
        MetadataFilter(date_from=date(2026, 12, 10), date_to=date(2026, 12, 1))

    empty = MetadataFilter()
    assert empty.is_empty() is True


def test_sidecar_edit_triggers_resync_and_filters_work_across_modes(tmp_path: Path) -> None:
    """Filters by source, doc_type, date range, and tags work across dense/keyword/hybrid."""
    settings = _settings(tmp_path)
    corpus = settings.storage.corpus_dir
    corpus.mkdir(parents=True)

    (corpus / "policy.md").write_text("Security policy mentions local storage.", encoding="utf-8")
    (corpus / "policy.md.meta.json").write_text(
        '{"date": "2026-11-15", "tags": ["security", "policy"]}',
        encoding="utf-8",
    )

    (corpus / "notes.txt").write_text("Engineering notes mention local storage.", encoding="utf-8")
    (corpus / "notes.txt.meta.json").write_text(
        '{"date": "2026-12-05", "tags": ["engineering"]}',
        encoding="utf-8",
    )

    (corpus / "archive.md").write_text("Legacy guide mentions local storage.", encoding="utf-8")
    (corpus / "archive.md.meta.json").write_text(
        '{"date": "2025-05-01", "tags": ["legacy", "security"]}',
        encoding="utf-8",
    )

    embedder = _UniformEmbedder()
    report1 = sync_corpus(settings, embedder=embedder)
    assert len(report1.ingested_files) == 3

    # Sidecar edit without touching notes.txt triggers incremental re-index of notes.txt only.
    (corpus / "notes.txt.meta.json").write_text(
        '{"date": "2026-12-06", "tags": ["engineering", "ops"]}',
        encoding="utf-8",
    )
    report2 = sync_corpus(settings, embedder=embedder)
    assert report2.ingested_files == ["notes.txt"]
    assert sorted(report2.unchanged_files) == ["archive.md", "policy.md"]

    retriever = QdrantRetriever(settings, embedder=embedder)

    # Filter by source across dense, keyword, and hybrid modes.
    for mode in ("dense", "keyword", "hybrid"):
        hits = retriever.retrieve(
            "local storage",
            mode=mode,  # type: ignore[arg-type]
            candidate_k=1,
            filters=MetadataFilter(sources=["notes.txt"]),
        )
        assert [h.source for h in hits] == ["notes.txt"]
        assert hits[0].doc_date == date(2026, 12, 6)
        assert hits[0].tags == ["engineering", "ops"]

    # Filter by doc_type.
    txt_hits = retriever.retrieve(
        "local storage",
        filters=MetadataFilter(doc_types=["txt"]),
    )
    assert [h.source for h in txt_hits] == ["notes.txt"]

    # Filter by tag + date_from combined (security + >= 2026-01-01 excludes archive.md).
    sec_recent = retriever.retrieve(
        "local storage",
        filters=MetadataFilter(tags=["security"], date_from=date(2026, 1, 1)),
    )
    assert [h.source for h in sec_recent] == ["policy.md"]

    # Filter by date_to excludes 2026 docs.
    old_hits = retriever.retrieve(
        "local storage",
        filters=MetadataFilter(date_to=date(2025, 12, 31)),
    )
    assert [h.source for h in old_hits] == ["archive.md"]
