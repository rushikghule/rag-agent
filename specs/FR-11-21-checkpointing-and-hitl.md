# Spec 11: FR-11 & FR-21 — SQLite Checkpointing & Human-in-the-Loop `interrupt()`

- **Functional Requirements**: FR-11 (persistent session checkpointing & resume), FR-21 (`interrupt()` approval for sensitive actions)
- **Phase**: Phase 5 — Tooling & Persistence

---

## 1. Scope

1. Add `langgraph-checkpoint-sqlite` and expose `open_sqlite_checkpointer(settings)` storing checkpoints at `<storage.qdrant_path>/checkpoints.sqlite3`.
2. Persist conversation `history` across `run_agent(..., checkpointer=..., thread_id=...)` invocations so multi-turn sessions resume across process restarts.
3. Implement `build_sensitive_action_graph`, `request_sensitive_action`, and `resume_sensitive_action` using LangGraph `interrupt()` and `Command(resume=...)` for:
   - `delete_document` (remove corpus file if present, delete Qdrant chunk vectors, update manifest)
   - `reindex_corpus` (call `reindex_collection(settings)`)
   - `write_tool` (delegated write-capable handler)
4. Screen every sensitive action via `screen_tool_call` (FR-20) before pausing for approval.
5. Wire `--thread-id` into `rag-assistant ask`, enforce explicit approval (`--yes` or prompt) on `rag-assistant reindex`, and add `rag-assistant delete-doc <source> [--yes]`.

---

## 2. Public Contracts

### Checkpointing (`rag_assistant.agent.checkpointing`)
- `checkpoint_db_path(settings: AppSettings) -> Path` (`<qdrant_path>/checkpoints.sqlite3`)
- `open_sqlite_checkpointer(settings: AppSettings) -> Iterator[SqliteSaver]`

### Session Resume (`rag_assistant.agent.graph`)
- `run_agent(..., checkpointer=..., thread_id=...)`:
  - Reads existing checkpointed `history` for `thread_id` when `history` argument is empty.
  - Resets per-turn budgets (`retry_count`, `steps_taken`, `tokens_used`, `trace`, `response`).
  - Appends `(user question, assistant answer)` to `history` at the end of each completed turn so subsequent turns on the same `thread_id` automatically carry conversation history.

### Sensitive Actions (`rag_assistant.agent.sensitive_actions`)
- `SensitiveActionType = Literal["delete_document", "reindex_corpus", "write_tool"]`
- `SensitiveActionRequest(action, target, reason="", payload={})`
- `SensitiveActionOutcome(status, action, target, thread_id, detail, approval_payload=None)`
- `request_sensitive_action(...) -> SensitiveActionOutcome`: pauses at `interrupt()` returning `status="pending_approval"`.
- `resume_sensitive_action(...) -> SensitiveActionOutcome`: resumes via `Command(resume={"approved": ..., "reason": ...})`, returning `status="executed"` or `status="rejected"`.

---

## 3. Acceptance Tests

1. `SqliteSaver` persists `run_agent` state to disk; closing and reopening a new `SqliteSaver` on the same `thread_id` resumes conversation `history` for follow-up query rewriting.
2. `request_sensitive_action` pauses at `interrupt()` with `status == "pending_approval"` without mutating Qdrant or disk.
3. `resume_sensitive_action(..., approved=False)` cancels cleanly (`status == "rejected"`) leaving files/index untouched.
4. `resume_sensitive_action(..., approved=True)` executes `delete_document` (deleting file, Qdrant vectors, manifest entry) and `reindex_corpus` (`status == "executed"`).
5. `screen_tool_call` blocks prompt-injected arguments/chunks before pausing/executing (`PromptInjectionError`).
6. CLI `ask --thread-id`, `reindex --yes`, and `delete-doc --yes` (and unapproved rejection) work deterministically.

