"""Deterministic unit tests for SHA-256 content hashing and ingestion manifest (FR-1)."""

from __future__ import annotations

from pathlib import Path

from rag_assistant.ingest import (
    IngestionManifest,
    ManifestEntry,
    ManifestStore,
    compute_file_sha256,
    plan_corpus_sync,
)


def test_compute_file_sha256_is_deterministic(tmp_path: Path) -> None:
    """Identical bytes produce identical SHA-256 hex digests; edits change the digest."""
    f1 = tmp_path / "a.txt"
    f2 = tmp_path / "b.txt"
    f1.write_text("hello world", encoding="utf-8")
    f2.write_text("hello world", encoding="utf-8")

    assert compute_file_sha256(f1) == compute_file_sha256(f2)
    f2.write_text("hello world!", encoding="utf-8")
    assert compute_file_sha256(f1) != compute_file_sha256(f2)


def test_manifest_store_round_trip(tmp_path: Path) -> None:
    """ManifestStore returns empty manifest when absent and round-trips entries atomically."""
    store = ManifestStore(tmp_path / "qdrant", "kb")
    empty = store.read()
    assert empty.collection_name == "kb"
    assert empty.entries == {}

    manifest = IngestionManifest(
        collection_name="kb",
        entries={
            "doc.md": ManifestEntry(
                relative_path="doc.md",
                sha256="deadbeef",
                size_bytes=12,
                doc_type="md",
                parser_used="fallback",
                chunk_ids=["doc.md#0"],
            )
        },
    )
    path = store.write(manifest)
    assert path.is_file()
    assert store.read() == manifest

    store.delete()
    assert not path.exists()


def test_plan_corpus_sync_detects_unchanged_new_modified_and_deleted(tmp_path: Path) -> None:
    """plan_corpus_sync skips unchanged files and detects additions, edits, and deletions."""
    corpus = tmp_path / "corpus"
    corpus.mkdir()

    unchanged_file = corpus / "unchanged.md"
    unchanged_file.write_text("# Same\nContent", encoding="utf-8")

    modified_file = corpus / "modified.txt"
    modified_file.write_text("v2 content", encoding="utf-8")

    new_file = corpus / "nested" / "new.md"
    new_file.parent.mkdir()
    new_file.write_text("# New", encoding="utf-8")

    manifest = IngestionManifest(
        collection_name="kb",
        entries={
            "unchanged.md": ManifestEntry(
                relative_path="unchanged.md",
                sha256=compute_file_sha256(unchanged_file),
                size_bytes=unchanged_file.stat().st_size,
                doc_type="md",
                parser_used="fallback",
                chunk_ids=["unchanged.md#0"],
            ),
            "modified.txt": ManifestEntry(
                relative_path="modified.txt",
                sha256="old_hash_value",
                size_bytes=10,
                doc_type="txt",
                parser_used="fallback",
                chunk_ids=["modified.txt#0"],
            ),
            "removed.pdf": ManifestEntry(
                relative_path="removed.pdf",
                sha256="removed_hash",
                size_bytes=200,
                doc_type="pdf",
                parser_used="fallback",
                chunk_ids=["removed.pdf#0"],
            ),
        },
    )

    plan = plan_corpus_sync(corpus, manifest)

    assert plan.unchanged == ["unchanged.md"]
    assert [p.relative_to(corpus).as_posix() for p in plan.to_ingest] == [
        "modified.txt",
        "nested/new.md",
    ]
    assert plan.deleted == ["removed.pdf"]
