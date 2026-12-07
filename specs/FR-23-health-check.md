# Spec 02: FR-23 — Startup Health Check (Ollama, Qdrant & Model Tags)

- **Functional Requirement**: FR-23
- **Phase**: Phase 1 — Foundation

---

## 1. Scope

Verify runtime readiness of all local dependencies before serving queries or ingestion:
1. **Ollama service reachability** (`GET <ollama.base_url>/api/tags`)
2. **Required model tags** (`ollama.generator_model` and `ollama.embedding_model`), reporting exact `ollama pull <model>` commands for any missing tag
3. **Embedded Qdrant readiness & index metadata compatibility** (`storage.qdrant_path`, `collection_name`, `IndexMetadataStore`, `assert_index_compatible`)

---

## 2. Public Contract (`rag_assistant.health`)

### Models
- `ComponentHealth(name: str, healthy: bool, detail: str, remediation: str | None = None)`
- `HealthReport(status: Literal["healthy", "unhealthy"], profile: ProfileName, checks: list[ComponentHealth], missing_models: list[str], pull_commands: list[str])`
- `StartupHealthError(RuntimeError)`

### Functions
- `run_health_check(settings: AppSettings, *, http_client: httpx.Client | None = None, timeout: float = 2.0) -> HealthReport`
- `ensure_healthy(settings: AppSettings, *, http_client: httpx.Client | None = None, timeout: float = 2.0) -> HealthReport` (raises `StartupHealthError` if `status != "healthy"`)

---

## 3. Deterministic Rules & Edge Cases

1. **Tag Matching**:
   - When a required model includes an explicit tag (`:` present, e.g. `qwen3.5:4b`), require an exact match in Ollama's returned `models[].name`.
   - When a required model omits a tag (e.g. `embeddinggemma`), accept either `<model>` or `<model>:latest`.
2. **Missing Models Remediation**:
   - `missing_models` preserves order `[generator_model, embedding_model]` (deduplicated if identical).
   - `pull_commands` contains `f"ollama pull {model}"` for each entry in `missing_models`.
3. **Ollama Unreachable / Non-200 / Malformed JSON**:
   - Mark `"ollama"` and `"models"` checks unhealthy; include `remediation="Start Ollama locally with: ollama serve"`.
4. **Qdrant & Index State**:
   - Open `QdrantClient(path=str(settings.storage.qdrant_path))` and close in `finally`.
   - If `IndexMetadata` does not exist yet on disk, Qdrant is still considered healthy (`"Qdrant ready (index not yet initialized)"`).
   - If `IndexMetadata` exists, verify `assert_index_compatible` AND `client.collection_exists(collection_name)`. On mismatch or missing collection, mark `"qdrant"` unhealthy with `remediation=f"rag-assistant reindex --profile {settings.profile}"`.
5. **CLI Contract (`rag-assistant health`)**:
   - `rag-assistant health [--profile local|dev|eval] [--config-dir <path>]`
   - Prints `HealthReport` as JSON and exits `0` if `status == "healthy"`, else exits `1`.

---

## 4. Acceptance Tests (`tests/test_health.py`)

1. Healthy check when Ollama returns both required tags and Qdrant is uninitialized or validly indexed.
2. Missing one or both models reports exact `missing_models` and `ollama pull <tag>` commands and `status == "unhealthy"`.
3. Tag matching distinguishes `qwen3.5:4b` vs `qwen3.5:9b`, while untagged model names accept `:latest`.
4. Unreachable Ollama or HTTP 500 produces `status == "unhealthy"` with `ollama serve` remediation.
5. Incompatible `IndexMetadata` marks `"qdrant"` unhealthy with `rag-assistant reindex` remediation.
6. `ensure_healthy` raises `StartupHealthError` when unhealthy and returns `HealthReport` when healthy.
7. CLI `rag-assistant health` returns exit code `0` on healthy and `1` on unhealthy.

