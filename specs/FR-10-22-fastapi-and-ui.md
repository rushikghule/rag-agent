# Spec 13: FR-10 & FR-22 — FastAPI Backend, SSE Streaming UI & Corpus Management

- **Functional Requirements**: FR-10 (streaming answers with clickable citations), FR-22 (corpus management API & UI), FR-21 (HITL approval for delete/reindex), FR-23 (`/health`), NFR-1 (zero external CDN assets)
- **Phase**: Phase 5 — Tooling & Persistence

---

## 1. Scope

1. Add `fastapi>=0.115,<1.0` and build `create_app(settings, ...)` in `rag_assistant.api.app`.
2. Expose REST & SSE endpoints:
   - `GET /` (self-contained local HTML/CSS/JS UI)
   - `GET /health` (`200` healthy / `503` unhealthy)
   - `POST /api/chat` (checkpointed multi-turn `run_agent`)
   - `POST /api/chat/stream` (SSE `status`, `token`, `citation`, `done` events after verification)
   - `GET /api/corpus` (per-document index status: `indexed`, `pending_ingest`, `stale`)
   - `POST /api/corpus/upload` (upload `.pdf`/`.md`/`.txt` + optional `tags`/`date` sidecar, sync immediately)
   - `GET /api/corpus/chunks/{chunk_id}` (fetch stored chunk provenance for clickable citations)
   - `DELETE /api/corpus/{source}` and `POST /api/reindex` (start FR-21 `interrupt()` returning `202` `pending_approval`)
   - `POST /api/approvals/{thread_id}` (resume `interrupt()` on explicit `approved` boolean)
3. Expose `rag-assistant serve [--profile ...] [--host 127.0.0.1] [--port 8000]`.

---

## 2. Deterministic Invariants

1. **Path Safety**: Shared `validate_relative_corpus_path` prevents path traversal (`..`, absolute paths) on upload, delete, and MCP lookups.
2. **Verified Streaming (FR-7 + FR-10 + FR-18)**: `POST /api/chat/stream` verifies answer citations and claims before streaming `token` and `citation` events; declined responses emit `citations=[]` and `refusal_reason`.
3. **HITL Gating (FR-21)**: Corpus `DELETE` and `REINDEX` never mutate disk or Qdrant directly; they always pause at LangGraph `interrupt()` and mutate only after `POST /api/approvals/{thread_id}` with `approved=true`.
4. **Offline UI (NFR-1)**: `GET /` contains zero external `<script>`, `<link>`, or network calls to external domains.

---

## 3. Acceptance Tests (`tests/test_api.py`)

1. `GET /` returns HTML UI with zero external URLs (`https://`/`http://` CDN scripts).
2. `GET /health` returns `200` when healthy and `503` when Ollama/models are unhealthy.
3. `POST /api/corpus/upload` rejects unsupported extensions and path traversal (`400`), accepts `.md`/`.txt`/`.pdf`, writes optional sidecar, indexes chunks, and updates `GET /api/corpus` status (`indexed`, `stale`, `pending_ingest`).
4. `POST /api/chat` persists multi-turn history per `thread_id` and `GET /api/corpus/chunks/{chunk_id}` returns full chunk payload for clickable citations.
5. `POST /api/chat/stream` emits valid SSE `status`, `token`, `citation`, and `done` events.
6. `DELETE /api/corpus/{source}` and `POST /api/reindex` return `202` `pending_approval`; `POST /api/approvals/{thread_id}` leaves state intact when `approved=false` and executes when `approved=true`.

