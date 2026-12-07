"""Deterministic unit tests for layout-aware and fallback document parsers (FR-14)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from rag_assistant.ingest import (
    CompositeDocumentParser,
    DoclingParser,
    DoclingUnavailableError,
    DocumentParseError,
    FallbackParser,
    detect_doc_type,
    scan_supported_files,
)


def _build_minimal_pdf(pages: list[str]) -> bytes:
    """Create a deterministic minimal multi-page PDF containing extractable ASCII text."""
    objects: list[bytes] = []

    # 1: Catalog, 2: Pages, 3: Helvetica Font
    page_obj_nums = [4 + i * 2 for i in range(len(pages))]
    kids_ref = " ".join(f"{num} 0 R" for num in page_obj_nums)

    objects.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objects.append(f"<< /Type /Pages /Kids [{kids_ref}] /Count {len(pages)} >>".encode("ascii"))
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    for idx, text in enumerate(pages):
        page_num = 4 + idx * 2
        content_num = page_num + 1
        escaped = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
        stream = f"BT /F1 12 Tf 72 720 Td ({escaped}) Tj ET".encode("ascii")
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_num} 0 R >>".encode("ascii")
        )
        objects.append(
            f"<< /Length {len(stream)} >>\nstream\n".encode("ascii") + stream + b"\nendstream"
        )

    chunks = [b"%PDF-1.4\n"]
    offsets = [0]
    for obj_id, obj_body in enumerate(objects, start=1):
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(f"{obj_id} 0 obj\n".encode("ascii") + obj_body + b"\nendobj\n")

    xref_pos = sum(len(c) for c in chunks)
    chunks.append(f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii"))
    for offset in offsets[1:]:
        chunks.append(f"{offset:010d} 00000 n \n".encode("ascii"))
    trailer = f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\nstartxref\n{xref_pos}\n%%EOF\n"
    chunks.append(trailer.encode("ascii"))
    return b"".join(chunks)


def test_detect_doc_type_and_scan_supported_files(tmp_path: Path) -> None:
    """Only supported extensions are scanned, sorted by relative POSIX path."""
    (tmp_path / "b.txt").write_text("beta", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.MD").write_text("# Alpha", encoding="utf-8")
    (tmp_path / "ignore.json").write_text("{}", encoding="utf-8")

    scanned = scan_supported_files(tmp_path)
    assert [p.relative_to(tmp_path).as_posix() for p in scanned] == ["b.txt", "sub/a.MD"]
    assert detect_doc_type(Path("doc.markdown")) == "md"

    with pytest.raises(ValueError, match="Unsupported file extension"):
        detect_doc_type(Path("image.png"))


def test_fallback_parser_markdown_headings_and_tables(tmp_path: Path) -> None:
    """Markdown parser preserves heading hierarchy, reading order, and table detection."""
    md_path = tmp_path / "policy.md"
    md_path.write_text(
        "# Security Policy\n"
        "General guidance.\n\n"
        "## Data Handling\n"
        "| Tier | Rule |\n"
        "| --- | --- |\n"
        "| Private | Local only |\n\n"
        "### Exceptions\n"
        "None allowed.\n",
        encoding="utf-8",
    )

    parsed = FallbackParser().parse(md_path, source_name="policy.md", content_hash="abc123")

    assert parsed.doc_type == "md"
    assert parsed.parser_used == "fallback"
    assert [s.section for s in parsed.sections] == [
        "Security Policy",
        "Security Policy > Data Handling",
        "Security Policy > Data Handling > Exceptions",
    ]
    assert parsed.sections[1].has_table is True
    assert parsed.sections[2].has_table is False


def test_fallback_parser_txt_and_empty_error(tmp_path: Path) -> None:
    """TXT files parse cleanly while whitespace-only files raise DocumentParseError."""
    txt_path = tmp_path / "notes.txt"
    txt_path.write_bytes(b"Line 1\r\nLine 2\r\n")

    parsed = FallbackParser().parse(txt_path, source_name="notes.txt", content_hash="h1")
    assert parsed.doc_type == "txt"
    assert parsed.sections[0].text == "Line 1\nLine 2"

    empty_path = tmp_path / "empty.txt"
    empty_path.write_text("   \n  ", encoding="utf-8")
    with pytest.raises(DocumentParseError, match="No extractable text"):
        FallbackParser().parse(empty_path, source_name="empty.txt", content_hash="h2")


def test_fallback_parser_pdf_pages_and_corrupt_pdf(tmp_path: Path) -> None:
    """PDF fallback extracts 1-indexed pages and fails cleanly on corrupt PDFs."""
    pdf_path = tmp_path / "guide.pdf"
    pdf_path.write_bytes(_build_minimal_pdf(["Page one intro.", "Page two details."]))

    parsed = FallbackParser().parse(pdf_path, source_name="guide.pdf", content_hash="pdfhash")
    assert parsed.doc_type == "pdf"
    assert [(s.page, s.text) for s in parsed.sections] == [
        (1, "Page one intro."),
        (2, "Page two details."),
    ]

    corrupt_path = tmp_path / "broken.pdf"
    corrupt_path.write_bytes(b"not a pdf")
    with pytest.raises(DocumentParseError, match="Failed to open PDF"):
        FallbackParser().parse(corrupt_path, source_name="broken.pdf", content_hash="bad")


def test_docling_parser_and_composite_fallback(tmp_path: Path) -> None:
    """Composite parser uses Docling when available and falls back on missing/erroring Docling."""
    md_path = tmp_path / "doc.md"
    md_path.write_text("# Title\nBody text.", encoding="utf-8")

    class _FakeConverter:
        def convert(self, _path: str) -> object:
            doc = SimpleNamespace(export_to_markdown=lambda: "# Title\nParsed by docling.")
            return SimpleNamespace(document=doc)

    docling_parser = DoclingParser(converter_factory=_FakeConverter)
    composite_ok = CompositeDocumentParser(primary=docling_parser)
    parsed_ok = composite_ok.parse(md_path, source_name="doc.md", content_hash="h1")
    assert parsed_ok.parser_used == "docling"
    assert parsed_ok.fallback_reason is None
    assert "Parsed by docling." in parsed_ok.sections[0].text

    class _UnavailableDocling:
        def parse(self, path: Path, *, source_name: str, content_hash: str) -> object:
            raise DoclingUnavailableError("docling not installed")

    composite_unavail = CompositeDocumentParser(primary=_UnavailableDocling())  # type: ignore[arg-type]
    parsed_fb1 = composite_unavail.parse(md_path, source_name="doc.md", content_hash="h1")
    assert parsed_fb1.parser_used == "fallback"
    assert parsed_fb1.fallback_reason == "docling not installed"

    class _CrashingConverter:
        def convert(self, _path: str) -> object:
            raise RuntimeError("OCR crash")

    composite_err = CompositeDocumentParser(
        primary=DoclingParser(converter_factory=_CrashingConverter)
    )
    parsed_fb2 = composite_err.parse(md_path, source_name="doc.md", content_hash="h1")
    assert parsed_fb2.parser_used == "fallback"
    assert "OCR crash" in (parsed_fb2.fallback_reason or "")
