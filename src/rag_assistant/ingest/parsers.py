"""Layout-aware document parsing with Docling and deterministic fallbacks (FR-14)."""

from __future__ import annotations

import logging
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Protocol

from pypdf import PdfReader

from rag_assistant.ingest.models import (
    DocType,
    DocumentParseError,
    DocumentSection,
    ParsedDocument,
)

logger = logging.getLogger(__name__)

EXTENSION_MAP: dict[str, DocType] = {
    ".pdf": "pdf",
    ".md": "md",
    ".markdown": "md",
    ".txt": "txt",
}

_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_TABLE_ROW_RE = re.compile(r"^\s*\|.+\|\s*$")


class DoclingUnavailableError(ImportError):
    """Raised when the optional docling dependency is not installed."""


class DocumentParser(Protocol):
    """Interface for document parsers converting files into ParsedDocument."""

    def parse(
        self,
        path: Path,
        *,
        source_name: str,
        content_hash: str,
    ) -> ParsedDocument:
        """Parse ``path`` into ordered sections."""
        ...


def detect_doc_type(path: Path) -> DocType:
    """Return normalized document type from file suffix or raise ValueError."""
    suffix = path.suffix.lower()
    doc_type = EXTENSION_MAP.get(suffix)
    if doc_type is None:
        supported = ", ".join(sorted(EXTENSION_MAP))
        raise ValueError(f"Unsupported file extension '{suffix}'. Supported: {supported}")
    return doc_type


def scan_supported_files(corpus_dir: Path) -> list[Path]:
    """Return deterministically sorted supported files inside ``corpus_dir``."""
    if not corpus_dir.exists():
        return []
    files = [
        path
        for path in corpus_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in EXTENSION_MAP
    ]
    return sorted(files, key=lambda p: p.relative_to(corpus_dir).as_posix())


def _normalize_text(raw: str) -> str:
    """Normalize line endings and trim outer blank lines while preserving structure."""
    normalized = raw.replace("\r\n", "\n").replace("\r", "\n")
    lines = [line.rstrip() for line in normalized.split("\n")]
    return "\n".join(lines).strip()


def _contains_markdown_table(text: str) -> bool:
    """Return True if a text block contains at least two consecutive pipe-table lines."""
    pipe_lines = sum(1 for line in text.splitlines() if _TABLE_ROW_RE.match(line))
    return pipe_lines >= 2


def _parse_markdown_sections(raw_text: str) -> list[DocumentSection]:
    """Split Markdown into ordered sections tagged with hierarchical heading paths."""
    normalized = _normalize_text(raw_text)
    if not normalized:
        return []

    heading_stack: list[tuple[int, str]] = []
    buffer: list[str] = []
    sections: list[DocumentSection] = []

    def flush() -> None:
        body = "\n".join(buffer).strip()
        buffer.clear()
        if not body:
            return
        section_path = " > ".join(title for _, title in heading_stack) or None
        sections.append(
            DocumentSection(
                text=body,
                page=None,
                section=section_path,
                has_table=_contains_markdown_table(body),
            )
        )

    for line in normalized.split("\n"):
        match = _HEADING_RE.match(line)
        if match:
            flush()
            level = len(match.group(1))
            title = match.group(2).strip()
            while heading_stack and heading_stack[-1][0] >= level:
                heading_stack.pop()
            heading_stack.append((level, title))
            continue
        buffer.append(line)

    flush()
    if not sections and heading_stack:
        title_only = " > ".join(title for _, title in heading_stack)
        sections.append(DocumentSection(text=title_only, section=title_only))
    return sections


def _parse_text_sections(raw_text: str) -> list[DocumentSection]:
    """Parse plain text into non-empty sections in reading order."""
    normalized = _normalize_text(raw_text)
    if not normalized:
        return []
    return [DocumentSection(text=normalized, page=None, section=None, has_table=False)]


def _parse_pdf_sections(path: Path) -> list[DocumentSection]:
    """Extract per-page text from PDF via pypdf."""
    try:
        reader = PdfReader(str(path))
    except Exception as exc:
        raise DocumentParseError(f"Failed to open PDF '{path}': {exc}") from exc

    sections: list[DocumentSection] = []
    for page_num, page in enumerate(reader.pages, start=1):
        try:
            raw = page.extract_text() or ""
        except Exception as exc:
            raise DocumentParseError(
                f"Failed to extract text from '{path}' page {page_num}: {exc}"
            ) from exc
        cleaned = _normalize_text(raw)
        if cleaned:
            sections.append(
                DocumentSection(
                    text=cleaned,
                    page=page_num,
                    section=None,
                    has_table=False,
                )
            )
    return sections


class FallbackParser:
    """Zero-heavy-dependency deterministic parser for PDF, Markdown, and TXT files."""

    def parse(
        self,
        path: Path,
        *,
        source_name: str,
        content_hash: str,
    ) -> ParsedDocument:
        """Parse a document into ordered sections using lightweight parsers."""
        doc_type = detect_doc_type(path)
        if doc_type == "pdf":
            sections = _parse_pdf_sections(path)
        elif doc_type == "md":
            sections = _parse_markdown_sections(path.read_text(encoding="utf-8"))
        else:
            sections = _parse_text_sections(path.read_text(encoding="utf-8"))

        if not sections:
            raise DocumentParseError(f"No extractable text found in '{source_name}'")

        return ParsedDocument(
            source=source_name,
            doc_type=doc_type,
            content_hash=content_hash,
            sections=sections,
            parser_used="fallback",
        )


def _default_docling_converter() -> Any:
    """Import and build a Docling DocumentConverter with OCR and table extraction enabled."""
    try:
        from docling.datamodel.base_models import InputFormat
        from docling.datamodel.pipeline_options import PdfPipelineOptions
        from docling.document_converter import DocumentConverter, PdfFormatOption
    except ImportError as exc:
        raise DoclingUnavailableError(
            "Optional dependency 'docling' is not installed. "
            "Install with `uv sync --extra docling` for layout/OCR parsing."
        ) from exc

    pdf_options = PdfPipelineOptions(do_ocr=True, do_table_structure=True)
    return DocumentConverter(
        format_options={
            InputFormat.PDF: PdfFormatOption(pipeline_options=pdf_options),
        }
    )


def _extract_docling_sections(doc: Any, doc_type: DocType) -> list[DocumentSection]:
    """Convert a Docling document object into ordered DocumentSections."""
    markdown_text = doc.export_to_markdown() if hasattr(doc, "export_to_markdown") else ""
    if doc_type == "md" or markdown_text.strip():
        return _parse_markdown_sections(markdown_text)
    return []


class DoclingParser:
    """Layout-aware and OCR-capable parser powered by Docling."""

    def __init__(self, converter_factory: Callable[[], Any] | None = None) -> None:
        self._converter_factory = converter_factory or _default_docling_converter

    def parse(
        self,
        path: Path,
        *,
        source_name: str,
        content_hash: str,
    ) -> ParsedDocument:
        """Parse a document via Docling, preserving headings, tables, and reading order."""
        doc_type = detect_doc_type(path)
        converter = self._converter_factory()
        result = converter.convert(str(path))
        sections = _extract_docling_sections(result.document, doc_type)
        if not sections:
            raise DocumentParseError(f"Docling produced no sections for '{source_name}'")
        return ParsedDocument(
            source=source_name,
            doc_type=doc_type,
            content_hash=content_hash,
            sections=sections,
            parser_used="docling",
        )


class CompositeDocumentParser:
    """Primary Docling parser with automatic fallback when Docling is absent or fails."""

    def __init__(
        self,
        *,
        primary: DocumentParser | None = None,
        fallback: DocumentParser | None = None,
    ) -> None:
        self._primary: DocumentParser = primary or DoclingParser()
        self._fallback: DocumentParser = fallback or FallbackParser()

    def parse(
        self,
        path: Path,
        *,
        source_name: str,
        content_hash: str,
    ) -> ParsedDocument:
        """Try primary parser first, falling back seamlessly on unavailability or failure."""
        try:
            return self._primary.parse(
                path,
                source_name=source_name,
                content_hash=content_hash,
            )
        except DoclingUnavailableError as exc:
            reason = str(exc)
            logger.debug("Docling unavailable for '%s'; using fallback parser.", source_name)
        except Exception as exc:
            reason = f"{type(exc).__name__}: {exc}"
            logger.warning(
                "Primary parser failed for '%s' (%s); falling back.",
                source_name,
                reason,
            )

        parsed = self._fallback.parse(
            path,
            source_name=source_name,
            content_hash=content_hash,
        )
        return parsed.model_copy(update={"fallback_reason": reason})
