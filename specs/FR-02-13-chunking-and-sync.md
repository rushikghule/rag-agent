# Spec 04: FR-2 & FR-13 — Deterministic Chunking & Corpus Synchronization

- **Functional Requirements**: FR-2, FR-13 (also enforces FR-3 embedding metadata compatibility)
- **Phase**: Phase 2 — Baseline RAG

---

## 1. Scope

1. Split `ParsedDocument` sections deterministically using `ChunkingSettings` (`chunk_size`, `chunk_overlap`), preserving `source`, `doc_type`, `page`, `section`, `content_hash`, `chunk_index`, and `has_table` metadata on every `DocumentChunk`.
2. Compute deterministic sparse vectors (`blake2b` token-bucket hashing with log-TF weights) alongside dense vectors from an injectable `DenseEmbedder`.
3. Synchronize a corpus directory against `IngestionManifest` and embedded Qdrant (`QdrantVectorIndex`):
   - Skip unchanged files (matching SHA-256)
   - Ingest new files
   - Replace modified files (delete old chunk vectors, upsert new chunk vectors)
   - Remove deleted files' vectors from Qdrant and drop them from the manifest

---

## 2. Contracts

### `DocumentChunk` (`rag_assistant.ingest.models`)
- `chunk_id: str` (`f"{source}#c{chunk_index:04d}"`)
- `text: str`
- `source: str`
- `doc_type: DocType`
- `content_hash: str`
- `page: int | None`
- `section: str | None`
- `chunk_index: int`
- `has_table: bool`
- `updated_at: datetime` (UTC)
- `tags: list[str]`

### Chunker (`rag_assistant.ingest.chunker`)
- `chunk_document(document: ParsedDocument, settings: ChunkingSettings) -> list[DocumentChunk]`
- Invariants:
  - Every chunk satisfies `1 <= len(chunk.text) <= settings.chunk_size` (unless an indivisible single token exceeds `chunk_size`, in which case it is hard-sliced to `<= chunk_size`).
  - `chunk_index` is strictly contiguous `0 .. N-1` across the entire document.
  - Identical `ParsedDocument` + `ChunkingSettings` always produces identical `chunk_id`s and chunk texts.

### Sparse Encoder (`rag_assistant.retrieve.sparse`)
- `compute_sparse_vector(text: str) -> tuple[list[int], list[float]]`
- Uses deterministic `hashlib.blake2b` (31-bit non-negative indices) on lowercased alphanumeric tokens (`[a-z0-9_]+`) with sublinear TF weights (`1.0 + math.log(tf)`), sorted by index.

### Vector Index & Sync (`rag_assistant.retrieve.qdrant_store`, `rag_assistant.ingest.sync`)
- `QdrantVectorIndex(qdrant_path, collection_name, embedding_dimension)` implements `ensure_ready`, `upsert_chunks`, `delete_chunks`, `count`, and `list_chunk_ids`.
- `sync_corpus(settings, *, embedder, parser=None, vector_index=None) -> SyncReport`
  - Rejects mismatched `embedder.model_name` / `embedder.dimension` or incompatible persisted `IndexMetadata` with `IndexCompatibilityError`.
  - Updates Qdrant + `IngestionManifest` consistently for additions, modifications, and deletions.

---

## 3. Acceptance Tests

1. Chunker respects `chunk_size` and `chunk_overlap`, prefers natural boundaries, keeps small sections/tables intact, and produces deterministic sequential `chunk_id`s and metadata (`source`, `page`, `section`).
2. Sparse encoder is deterministic across invocations, ignores punctuation noise, and emits sorted unique indices.
3. End-to-end `sync_corpus` with embedded Qdrant + deterministic fake embedder:
   - Initial sync ingests PDF/MD/TXT files and writes `IndexMetadata` + `IngestionManifest`.
   - Re-running with no changes skips all files (`embed_documents` called 0 times).
   - Modifying a file deletes its old chunk IDs from Qdrant and upserts the updated chunks.
   - Deleting a file removes all its vectors from Qdrant and removes its entry from the manifest.
   - Changing `embedding_model`, `embedding_dimension`, or `chunk_size` in settings raises `IndexCompatibilityError` without corrupting the index.

