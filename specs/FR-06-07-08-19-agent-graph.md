# Spec 10: FR-6, FR-7, FR-8, FR-19 & NFR-4 — LangGraph Agentic Workflow

- **Functional Requirements**: FR-6 (grade & rewrite with max retries), FR-7 (claim verification), FR-8 (calibrated refusal threshold), FR-19 (per-query step/retry/timeout/token limits)
- **Non-Functional Requirements**: NFR-4 (step-level observability trace)
- **Phase**: Phase 4 — Agentic Layer (LangGraph 1.x)

---

## 1. Scope

1. Add `AgentSettings` (`max_steps`, `max_retries`, `timeout_seconds`, `token_budget`, `evidence_score_threshold`, `min_relevant_chunks`) to `AppSettings`.
2. Build a compiled LangGraph `StateGraph` (`build_rag_graph` / `run_agent`) orchestrating:
   - `contextualize` (FR-17)
   - `route` (FR-5: `direct_answer`, `single_retrieval`, `multi_hop_retrieval`, `out_of_scope`)
   - `retrieve` (single or multi-hop queries + FR-20 injection scan)
   - `grade` (FR-6 + FR-8 score floor & LLM relevance grading)
   - `rewrite_query` (FR-6 bounded retry loop up to `max_retries`)
   - `generate` (FR-18 structured citations from `<untrusted_context>`)
   - `verify` (FR-7 claim-level support verification + deterministic citation check)
   - `refuse` (FR-8 / FR-19 calibrated or budget-exceeded refusal)
3. Enforce per-query budgets (`max_steps`, `max_retries`, `timeout_seconds`, `token_budget`) at every node boundary with graceful failure messages.
4. Emit structured `AgentTraceStep` entries (`NFR-4`) for every node execution.
5. Upgrade `rag-assistant ask` to use `run_agent` by default (`--trace` and `--baseline` flags).

---

## 2. Public Contracts

### `AgentSettings` (`rag_assistant.config.settings`)
- `max_steps: int = 12` (`>= 3`)
- `max_retries: int = 2` (`>= 0`)
- `timeout_seconds: float = 30.0` (`> 0`)
- `token_budget: int = 8192` (`>= 128`)
- `evidence_score_threshold: float = 0.0` (`>= 0.0`)
- `min_relevant_chunks: int = 1` (`>= 1`)

### `AgentTraceStep` & `AgentRunResult` (`rag_assistant.agent.graph`)
- `AgentTraceStep(step_index, node, inputs_summary, retrieved_chunk_ids, scores, decision, tokens_used, elapsed_ms)`
- `AgentRunResult(response: RagResponse, trace: list[AgentTraceStep], route: RouteKind | None, retry_count: int, tokens_used: int)`
- `build_rag_graph(settings, *, retriever, chat_client, checkpointer=None)`
- `run_agent(question, settings, *, retriever, chat_client, history=(), filters=None, checkpointer=None, thread_id=None) -> AgentRunResult`

---

## 3. Deterministic Invariants

1. **Bounded Retries**: `rewrite_query` executes at most `settings.agent.max_retries` times.
2. **Budget Enforcement**: Exceeding `max_steps`, `timeout_seconds`, or `token_budget` gracefully transitions to `refuse` with `refusal_reason="budget_exceeded: <reason>"`.
3. **Zero Unverified Claims/Citations**: Any response returned from retrieval must pass both `validate_citations` and the `verify` claim-support check; failures decline safely.
4. **Trace Completeness**: Every visited node appends an `AgentTraceStep` with `step_index`, `node`, `retrieved_chunk_ids`, `scores`, `decision`, `tokens_used`, and `elapsed_ms`.

---

## 4. Acceptance Tests

1. `direct_answer` and `out_of_scope` routes behave deterministically without invoking retrieval.
2. `multi_hop_retrieval` runs multiple sub-queries, deduplicates chunks, grades, generates, verifies, and returns cited answers.
3. Low-relevance initial retrieval triggers `rewrite_query` -> re-retrieval -> grounded verified answer (FR-6).
4. Sub-threshold scores or exhausted retries trigger calibrated refusal (`declined=True`, FR-8).
5. Unsupported claim caught in `verify` node triggers refusal (`claim_verification_failed`, FR-7).
6. Exceeding `max_steps`, `token_budget`, or `timeout_seconds` returns graceful refusal (`budget_exceeded: ...`, FR-19).
7. Multi-turn follow-up history rewrites query before routing and retrieval (FR-17).
8. Observability trace captures all visited steps with IDs, scores, and decisions (NFR-4).

