# Spec 00: Phase 1 Foundation & Qdrant Embedded RRF Hybrid-Fusion Spike

- **Phase**: Phase 1 — Foundation
- **Traceability**: BRD Section 6, Section 9, Section 12 (Phase 1), Appendix A (Qdrant embedded mode with RRF fusion), NFR-3, NFR-7

---

## 1. Scope

1. Initialize the `rag-agent` repository structure with `uv` packaging (`pyproject.toml`, `uv.lock`), `.gitignore`, and modular package layout under `src/rag_assistant/`:
   - `config`, `ingest`, `retrieve`, `agent`, `mcp_server`, `eval`, `api`
2. Establish clean-code tooling (`ruff` lint + format rules, `pytest` strict test discovery and markers).
3. Execute a deterministic **Qdrant embedded-mode RRF hybrid-fusion spike** (`QdrantClient(":memory:")` and disk-backed local `QdrantClient(path=...)`) using named dense + sparse vectors and `Prefetch` + `FusionQuery(fusion=Fusion.RRF)` via `query_points`.

---

## 2. Repository Layout Contract

```text
rag-agent/
├── AGENTS.md
├── rule.md
├── pyproject.toml
├── uv.lock
├── .gitignore
├── docs/
│   └── BRD - Local Agentic RAG Knowledge Assistant.docx
├── specs/
│   └── 00-foundation-and-rrf-spike.md
├── src/
│   └── rag_assistant/
│       ├── __init__.py
│       ├── config/__init__.py
│       ├── ingest/__init__.py
│       ├── retrieve/
│       │   ├── __init__.py
│       │   └── qdrant_spike.py
│       ├── agent/__init__.py
│       ├── mcp_server/__init__.py
│       ├── eval/__init__.py
│       └── api/__init__.py
└── tests/
    ├── test_foundation.py
    └── test_qdrant_rrf_spike.py
```

---

## 3. Spike Input / Output Contract (`retrieve.qdrant_spike`)

### Data Types
- `SpikeDocument(chunk_id: str, text: str, dense_vector: list[float], sparse_indices: list[int], sparse_values: list[float], metadata: dict[str, object])`
- `SpikeHit(chunk_id: str, score: float, text: str, metadata: dict[str, object])`

### Function: `run_embedded_rrf_spike(...) -> list[SpikeHit]`
- **Inputs**:
  - `documents`: non-empty sequence of `SpikeDocument` (all sharing a consistent dense dimension `> 0`)
  - `query_dense`: `list[float]` matching the dense dimension
  - `query_sparse_indices`: `list[int]`, `query_sparse_values`: `list[float]` (equal length)
  - `storage_path`: `Path | None = None` (`None` uses `:memory:`, a `Path` persists to disk and reopens to verify persistence)
  - `candidate_k`: `int = 10` (`>= 1`)
  - `top_k`: `int = 3` (`>= 1`)
- **Output**:
  - `list[SpikeHit]` ordered by descending RRF score, length `<= top_k`.

---

## 4. Deterministic Invariants

1. **No Docker / Network Required**: The embedded Qdrant spike runs 100% locally (`:memory:` and `tmp_path` on disk).
2. **RRF Fusion Behavior**: A document ranked high by *both* dense and sparse prefetch sub-queries achieves a strictly higher RRF score than documents ranked high by only one modality (when ranks are symmetric).
3. **Persistence Round-Trip**: Upserting into a disk-backed `Path`, closing the client, and reopening a new `QdrantClient(path=...)` preserves points and executes RRF `query_points` identically.
4. **Input Validation**: Empty `documents`, mismatched dense vector dimensions, mismatched sparse index/value lengths, or non-positive `candidate_k`/`top_k` raise `ValueError`.
5. **Code Standards**: `ruff check` and `pytest` exit `0` with zero warnings treated as errors in our own modules.

---

## 5. Failure Modes & Decision Gate

- If `qdrant-client` local/embedded mode raises `NotImplementedError` or fails `Prefetch` + `FusionQuery(fusion=Fusion.RRF)` on `query_points`:
  - Record failure in `rule.md` and switch Qdrant decision to Docker Compose (`qdrant/qdrant`) before FR-4/FR-15.
- If all acceptance tests pass:
  - Lock Qdrant embedded mode as the default local backend.

---

## 6. Acceptance Tests (`tests/`)

1. `test_package_layout_importable`: All 7 subpackages under `rag_assistant` import cleanly and expose `__version__`.
2. `test_embedded_rrf_spike_in_memory_fuses_dense_and_sparse`: Verifies a document strong in both modalities outranks single-modality matches via RRF.
3. `test_embedded_rrf_spike_disk_persistence`: Upserts to `tmp_path`, closes client, reopens client, queries again, and verifies deterministic top-k results and payload metadata.
4. `test_embedded_rrf_spike_validates_inputs`: Verifies `ValueError` on mismatched vector dims, sparse length mismatch, empty docs, and invalid `top_k`.

