# Spec 01: FR-24 — Configuration Profiles, Index Metadata & Reindex Command

- **Functional Requirement**: FR-24 (also enforces NFR-1 local privacy & lays groundwork for FR-3)
- **Phase**: Phase 1 — Foundation

---

## 1. Scope

1. Load typed application settings from profile TOML files (`configs/local.toml`, `configs/dev.toml`, `configs/eval.toml`) with environment variable overrides (`RAG_*` with `__` nested delimiter).
2. Enforce profile invariants (local-only Ollama URL when `privacy.allow_outbound = false`, `chunk_overlap < chunk_size`, `candidate_k >= top_k`, positive dimensions).
3. Persist and validate `IndexMetadata` alongside the Qdrant collection (`embedding_model`, `embedding_dimension`, `chunk_size`, `chunk_overlap`, `collection_name`, `schema_version`, `created_at`).
4. Reject incompatible index configurations with `IndexCompatibilityError` and provide a deterministic `reindex` command (`rag-assistant reindex --profile <name>`) that resets the collection and writes fresh metadata.

---

## 2. Configuration Schema (`rag_assistant.config.settings`)

- `ProfileName = Literal["local", "dev", "eval"]`
- `RetrievalMode = Literal["dense", "keyword", "hybrid"]`

### Nested Sections
- `PrivacySettings`: `allow_outbound: bool = False`
- `OllamaSettings`: `base_url: str`, `generator_model: str`, `embedding_model: str`, `embedding_dimension: int`, `temperature: float`, `seed: int`
- `ChunkingSettings`: `chunk_size: int = 512`, `chunk_overlap: int = 64`
- `RetrievalSettings`: `mode: RetrievalMode = "hybrid"`, `candidate_k: int = 20`, `top_k: int = 5`, `score_threshold: float = 0.0`
- `StorageSettings`: `qdrant_path: Path`, `corpus_dir: Path`, `collection_name: str = "knowledge_base"`
- `LoggingSettings`: `level: Literal["DEBUG", "INFO", "WARNING", "ERROR"] = "INFO"`

### Validation Rules
1. If `privacy.allow_outbound` is `False`, `ollama.base_url` host must be loopback (`localhost`, `127.0.0.1`, or `::1`).
2. `chunking.chunk_size >= 64` and `0 <= chunking.chunk_overlap < chunking.chunk_size`.
3. `retrieval.top_k >= 1` and `retrieval.candidate_k >= retrieval.top_k`.
4. `retrieval.score_threshold >= 0.0`.
5. `ollama.embedding_dimension >= 1`.

### Precedence (`load_settings`)
1. Explicit keyword overrides (if passed programmatically)
2. Environment variables (`RAG_PROFILE`, `RAG_RETRIEVAL__TOP_K`, etc.)
3. Selected profile TOML (`configs/<profile>.toml`)
4. Pydantic model defaults

---

## 3. Index Metadata & Reindex Contract (`rag_assistant.config.index_metadata`)

### `IndexMetadata`
- `schema_version: int = 1`
- `collection_name: str`
- `embedding_model: str`
- `embedding_dimension: int`
- `chunk_size: int`
- `chunk_overlap: int`
- `created_at: datetime` (UTC)

### Metadata File Path
- `<storage.qdrant_path>/<storage.collection_name>.metadata.json`

### Operations
- `IndexMetadata.from_settings(settings) -> IndexMetadata`
- `IndexMetadataStore(qdrant_path, collection_name).read() -> IndexMetadata | None`
- `IndexMetadataStore(qdrant_path, collection_name).write(metadata) -> Path`
- `assert_index_compatible(existing: IndexMetadata, settings: AppSettings) -> None`: raises `IndexCompatibilityError` listing mismatched fields and instructing `rag-assistant reindex --profile <profile>`.
- `reindex_collection(settings: AppSettings) -> IndexMetadata`: deletes any existing Qdrant collection with `collection_name`, recreates the hybrid collection (`dense` cosine vector of `embedding_dimension` + `sparse` vector), and atomically persists new `IndexMetadata`.

---

## 4. CLI Contract (`rag_assistant.cli`)

- `rag-assistant config show [--profile local|dev|eval]` → prints resolved settings as formatted JSON (exit code 0).
- `rag-assistant reindex [--profile local|dev|eval]` → rebuilds Qdrant collection and metadata, prints confirmation JSON (exit code 0).

---

## 5. Acceptance Tests

1. All three profiles (`local`, `dev`, `eval`) load cleanly from `configs/*.toml` with expected profile-specific values.
2. `RAG_*` env overrides override TOML values cleanly; unknown profile raises `FileNotFoundError` / `ValueError`.
3. Non-loopback `ollama.base_url` is rejected when `allow_outbound=False`, and allowed only when `allow_outbound=True`.
4. Invalid chunking (`overlap >= size`) and retrieval (`candidate_k < top_k`) raise `ValidationError`.
5. `IndexMetadataStore` round-trips JSON atomically; `assert_index_compatible` succeeds when matching and raises `IndexCompatibilityError` with mismatch details when embedding model, dimension, chunk size, or overlap changes.
6. `reindex_collection` creates/replaces the embedded Qdrant collection with the configured vector dimension and persists matching `IndexMetadata`.
7. CLI `config show` and `reindex` execute deterministically and return exit code 0.

