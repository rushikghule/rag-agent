# Spec 03: FR-14 & FR-1 — Layout-Aware Parsing, Fallback & Content-Hash Manifest

- **Functional Requirements**: FR-14, FR-1 (plus corpus diff foundation for FR-13)
- **Phase**: Phase 2 — Baseline RAG

---

## 1. Scope

1. Parse supported corpus files (`.pdf`, `.md`, `.markdown`, `.txt`) into structured `ParsedDocument` objects preserving reading order, headings (`section`), page numbers (`page`), and tables.
2. Prefer `DoclingParser` (layout-aware + OCR for scanned PDFs) when the optional `docling` package is installed; automatically fall back to `FallbackParser` (`pypdf` for PDFs, structural Markdown/TXT parser) if `docling` is unavailable or conversion fails.
3. Compute deterministic SHA-256 content hashes and persist an atomic `IngestionManifest` (`<qdrant_path>/<collection_name>.manifest.json`) so unchanged files are skipped on subsequent runs.

---

## 2. Data Contracts (`rag_assistant.ingest.models`)

- `DocType = Literal["pdf", "md", "txt"]`
- `ParserKind = Literal["docling", "fallback"]`
- `DocumentSection(text: str, page: int | None = None, section: str | None = None, has_table: bool = False)`
- `ParsedDocument(source: str, doc_type: DocType, content_hash: str, sections: list[DocumentSection], parser_used: ParserKind, fallback_reason: str | None = None)`
- `DocumentParseError(RuntimeError)`

---

## 3. Parser Contract (`rag_assistant.ingest.parsers`)

### Supported Extensions
- `.pdf` -> `"pdf"`
- `.md`, `.markdown` -> `"md"`
- `.txt` -> `"txt"`
- Any other extension raises `ValueError` in `detect_doc_type` and is skipped by `scan_supported_files`.

### `FallbackParser`
- **Markdown**: Tracks heading stack (`#`..`######`) into `"Parent > Child"` `section` paths; preserves reading order and Markdown table blocks (`has_table=True`); normalizes whitespace while retaining paragraph/table newlines.
- **Text**: Normalizes line endings (`\r\n` -> `\n`) and emits non-empty text sections (`page=None`, `section=None`).
- **PDF**: Reads via `pypdf.PdfReader`, emits one `DocumentSection` per non-empty page (`page=1..N`, `section=None`). Raises `DocumentParseError` if PDF cannot be read or yields no extractable text.

### `DoclingParser` & `CompositeDocumentParser`
- `DoclingParser` imports `docling` lazily and enables PDF OCR + table structure options.
- `CompositeDocumentParser` tries `DoclingParser` first; if `docling` is not installed (`DoclingUnavailableError`) or raises any conversion error, logs a warning and invokes `FallbackParser`, populating `fallback_reason`.

---

## 4. Manifest & Content-Hash Contract (`rag_assistant.ingest.manifest`)

- `compute_file_sha256(path: Path) -> str`: 64 KB buffered binary SHA-256 hex digest.
- `ManifestEntry(relative_path: str, sha256: str, size_bytes: int, doc_type: DocType, parser_used: ParserKind, chunk_ids: list[str], updated_at: datetime)`
- `IngestionManifest(schema_version: int = 1, collection_name: str, entries: dict[str, ManifestEntry])`
- `ManifestStore(qdrant_path: Path, collection_name: str)`: atomic read/write to `<qdrant_path>/<collection_name>.manifest.json`.
- `CorpusPlan(unchanged: list[str], to_ingest: list[Path], deleted: list[str])`
- `plan_corpus_sync(corpus_dir: Path, manifest: IngestionManifest) -> CorpusPlan`:
  - Normalizes relative paths to POSIX (`/`).
  - Unchanged: relative path exists in `manifest.entries` with identical `sha256`.
  - To ingest: new file or changed `sha256`.
  - Deleted: entry in `manifest.entries` no longer present in `corpus_dir`.

---

## 5. Acceptance Tests

1. `FallbackParser` parses Markdown headings/tables into ordered sections with hierarchical `section` metadata.
2. `FallbackParser` parses TXT files and rejects empty/unsupported files cleanly.
3. `FallbackParser` parses a multi-page PDF via `pypdf` with 1-indexed `page` numbers and raises `DocumentParseError` on corrupt PDFs.
4. `CompositeDocumentParser` uses primary `DoclingParser` when available and falls back cleanly on missing `docling` or conversion failure, recording `fallback_reason`.
5. `compute_file_sha256` and `ManifestStore` persist deterministically and atomically.
6. `plan_corpus_sync` accurately classifies new, unchanged, modified, and deleted files.

