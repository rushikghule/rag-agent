# Spec 15: FR-26, CI & Phase 7 Docs — Answer Ratings, Golden-Set Promotion & Reproducibility

- **Functional Requirement**: FR-26 (user answer ratings, comments, trace storage, golden-set promotion)
- **Phase**: Phase 6 & Phase 7 — Hardening & Documentation

---

## 1. Scope

1. Store `AnswerRating` records (`rating_id`, `thread_id`, `question`, `answer`, `rating` `"up"|"down"`, `score` `1..5`, `comment`, `declined`, `cited_sources`, `cited_chunk_ids`, `trace`, `created_at`) atomically via `FeedbackStore`.
2. Implement `promote_to_golden_set(rating_id, golden_path, *, reference_answer=None) -> GoldenExample` converting stored feedback into valid `GoldenExample` entries loadable by `load_golden_set`.
3. Expose REST endpoints (`POST /api/ratings`, `GET /api/ratings`, `POST /api/ratings/{rating_id}/promote`) and inline UI rating/promotion controls in `index.html`.
4. Add `.github/workflows/ci.yml` executing `uv sync --frozen`, `ruff check .`, `ruff format --check .`, and `pytest -v`.
5. Add reviewer-ready `README.md` with Mermaid architecture diagram and reproducible setup commands.

---

## 2. Deterministic Invariants

1. **Trace Preservation**: Every stored rating preserves the exact `AgentTraceStep` list and cited provenance provided at rating time.
2. **Idempotent Promotion**: Promoting the same `rating_id` twice updates the existing `GoldenExample` (`id="rated-{rating_id}"`) rather than duplicating entries.
3. **Path Safety on API Promotion**: Optional `golden_set_path` in `POST /api/ratings/{id}/promote` must stay inside `settings.storage.qdrant_path` (rejecting traversal with HTTP `400`).

---

## 3. Acceptance Tests

1. `FeedbackStore` persists ratings atomically and round-trips `trace` and comments.
2. `promote_to_golden_set` writes/updates a valid `GoldenExample` loadable by `load_golden_set` and avoids duplicates on repeated promotion.
3. FastAPI `POST /api/ratings`, `GET /api/ratings`, and `POST /api/ratings/{id}/promote` return expected codes and block path traversal (`400`).

