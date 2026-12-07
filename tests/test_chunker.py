"""Deterministic unit tests for boundary-aware chunking (FR-2)."""

from __future__ import annotations

from rag_assistant.config import ChunkingSettings
from rag_assistant.ingest import DocumentSection, ParsedDocument, chunk_document


def test_chunk_document_preserves_metadata_and_contiguous_ids() -> None:
    """Chunks retain source, page, section, and contiguous deterministic IDs."""
    doc = ParsedDocument(
        source="guide.pdf",
        doc_type="pdf",
        content_hash="abc",
        parser_used="fallback",
        sections=[
            DocumentSection(text="Short page one.", page=1, section="Overview"),
            DocumentSection(
                text=" ".join(f"Sentence {i} explains RAG retrieval clearly." for i in range(15)),
                page=2,
                section="Retrieval",
            ),
        ],
    )
    settings = ChunkingSettings(chunk_size=120, chunk_overlap=24)

    chunks_first = chunk_document(doc, settings)
    chunks_second = chunk_document(doc, settings)

    assert chunks_first == chunks_second
    assert len(chunks_first) >= 4
    assert [c.chunk_index for c in chunks_first] == list(range(len(chunks_first)))
    assert [c.chunk_id for c in chunks_first] == [
        f"guide.pdf#c{i:04d}" for i in range(len(chunks_first))
    ]
    assert chunks_first[0].page == 1
    assert chunks_first[0].section == "Overview"
    assert all(c.page == 2 and c.section == "Retrieval" for c in chunks_first[1:])
    assert all(1 <= len(c.text) <= 120 for c in chunks_first)


def test_chunk_document_keeps_small_table_intact_and_handles_long_token() -> None:
    """Tables within chunk_size are not split; indivisible long tokens terminate cleanly."""
    table = "| Key | Value |\n| --- | --- |\n| A | 1 |"
    long_token = "x" * 150
    doc = ParsedDocument(
        source="notes.md",
        doc_type="md",
        content_hash="def",
        parser_used="fallback",
        sections=[
            DocumentSection(text=table, section="Table", has_table=True),
            DocumentSection(text=long_token, section="Token"),
        ],
    )
    settings = ChunkingSettings(chunk_size=80, chunk_overlap=16)

    chunks = chunk_document(doc, settings)

    assert chunks[0].text == table
    assert chunks[0].has_table is True
    assert all(1 <= len(c.text) <= 80 for c in chunks)
    assert "".join(c.text for c in chunks[1:])
