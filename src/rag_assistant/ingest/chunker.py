"""Deterministic boundary-aware document chunking (FR-2)."""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime

from rag_assistant.config.settings import ChunkingSettings
from rag_assistant.ingest.models import DocumentChunk, ParsedDocument

_SEPARATORS: tuple[str, ...] = ("\n\n", "\n", ". ", "! ", "? ", "; ", " ")


def _find_split_end(text: str, start: int, max_end: int) -> int:
    """Choose the rightmost natural boundary inside the upper half of [start, max_end]."""
    if max_end >= len(text):
        return len(text)

    min_preferred = start + max(1, (max_end - start) // 2)
    window = text[start:max_end]
    for sep in _SEPARATORS:
        rel_idx = window.rfind(sep)
        if rel_idx == -1:
            continue
        candidate = start + rel_idx + len(sep)
        if candidate > min_preferred:
            return candidate
    return max_end


def _advance_next_start(text: str, start: int, end: int, overlap: int) -> int:
    """Compute the next window start guaranteeing forward progress."""
    if overlap <= 0:
        next_start = end
    else:
        raw_next = max(start + 1, end - overlap)
        # Snap to the start of the next word if landing mid-word, without skipping past `end`.
        if raw_next > 0 and raw_next < end and not text[raw_next - 1].isspace():
            space_idx = text.find(" ", raw_next, end)
            if space_idx != -1 and space_idx + 1 < end:
                raw_next = space_idx + 1
        next_start = raw_next

    while next_start < len(text) and text[next_start].isspace():
        next_start += 1
    return max(start + 1, next_start)


def _split_section_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a section string into non-empty chunks bounded by ``chunk_size``."""
    stripped = text.strip()
    if not stripped:
        return []
    if len(stripped) <= chunk_size:
        return [stripped]

    pieces: list[str] = []
    start = 0
    total_len = len(stripped)

    while start < total_len:
        max_end = min(total_len, start + chunk_size)
        end = _find_split_end(stripped, start, max_end)
        chunk_text = stripped[start:end].strip()
        if chunk_text:
            pieces.append(chunk_text)
        if end >= total_len:
            break
        start = _advance_next_start(stripped, start, end, chunk_overlap)

    return pieces


def chunk_document(
    document: ParsedDocument,
    settings: ChunkingSettings,
    *,
    doc_date: date | None = None,
    tags: Sequence[str] = (),
    updated_at: datetime | None = None,
) -> list[DocumentChunk]:
    """Chunk a ParsedDocument deterministically while preserving provenance metadata."""
    chunks: list[DocumentChunk] = []
    chunk_index = 0
    doc_date_int = DocumentChunk.compute_doc_date_int(doc_date)
    clean_tags = [tag.strip() for tag in tags if tag.strip()]

    for section in document.sections:
        for piece in _split_section_text(
            section.text,
            chunk_size=settings.chunk_size,
            chunk_overlap=settings.chunk_overlap,
        ):
            chunks.append(
                DocumentChunk(
                    chunk_id=f"{document.source}#c{chunk_index:04d}",
                    text=piece,
                    source=document.source,
                    doc_type=document.doc_type,
                    content_hash=document.content_hash,
                    page=section.page,
                    section=section.section,
                    chunk_index=chunk_index,
                    has_table=section.has_table,
                    doc_date=doc_date,
                    doc_date_int=doc_date_int,
                    updated_at=updated_at,
                    tags=list(clean_tags),
                )
            )
            chunk_index += 1

    return chunks
