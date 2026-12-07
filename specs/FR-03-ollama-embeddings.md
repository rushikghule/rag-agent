# Spec 05: FR-3 — Local Ollama Embeddings & Model-Mixing Guard

- **Functional Requirement**: FR-3 (plus NFR-1 local-only Ollama boundary)
- **Phase**: Phase 2 — Baseline RAG

---

## 1. Scope

1. Implement `OllamaEmbedder` targeting local Ollama's `/api/embed` endpoint with configurable batching, timeouts, and strict dimension checking.
2. Enforce strict model-mixing prevention across both ingestion (`sync_corpus`) and query embedding (`ensure_index_compatibility`).
3. Add `rag-assistant ingest` CLI command wiring startup health check, `OllamaEmbedder`, and `sync_corpus`.

---

## 2. Public Contract (`rag_assistant.ingest.embedder`)

- `EmbeddingError(RuntimeError)`
- `OllamaEmbedder(settings: AppSettings, *, http_client: httpx.Client | None = None, batch_size: int = 32, timeout: float = 30.0)`:
  - `model_name -> str` (`settings.ollama.embedding_model`)
  - `dimension -> int` (`settings.ollama.embedding_dimension`)
  - `embed_documents(texts: Sequence[str]) -> list[list[float]]`
  - `embed_query(text: str) -> list[float]`
- `validate_embedder_settings(embedder: DenseEmbedder, settings: AppSettings) -> None`

---

## 3. Deterministic Invariants

1. **Batching & Order**: `embed_documents` preserves input order across batches (`batch_size >= 1`) and returns `[]` for empty input without making HTTP requests.
2. **Dimension Guard**: If any vector returned by `/api/embed` has `len(vec) != dimension`, raise `IndexCompatibilityError` immediately before any vector is written to Qdrant.
3. **Failure Handling**: HTTP errors, invalid JSON, missing `"embeddings"`, or returned embedding count `!= len(batch)` raise `EmbeddingError`.
4. **Empty Query Guard**: `embed_query("")` or whitespace-only raises `ValueError`.
5. **CLI `ingest`**:
   - `rag-assistant ingest [--profile local|dev|eval] [--config-dir <path>] [--skip-health-check]`
   - Runs `ensure_healthy` (unless `--skip-health-check`), then `sync_corpus`, prints JSON `SyncReport`, and exits `0` on success or `1` on health/compatibility/embedding failure.

---

## 4. Acceptance Tests

1. `OllamaEmbedder.embed_documents` batches deterministically (`batch_size=2` over 5 texts -> 3 requests) and preserves vector order.
2. Empty `embed_documents([])` makes zero HTTP requests and returns `[]`.
3. `embed_query` rejects blank queries with `ValueError` and returns the expected vector.
4. Returned vector dimension mismatch raises `IndexCompatibilityError`.
5. HTTP error / malformed payload / count mismatch raises `EmbeddingError`.
6. `sync_corpus` with `OllamaEmbedder` (`MockTransport`) ingests files into embedded Qdrant and deduplicates on rerun.
7. CLI `rag-assistant ingest` exits `0` on success and `1` on `StartupHealthError` / `IndexCompatibilityError`.

