# Spec 09: FR-5, FR-17 & FR-20 — Query Router, Multi-Turn Rewriter & Injection Guardrails

- **Functional Requirements**: FR-5 (query routing), FR-17 (multi-turn standalone rewriting), FR-20 (untrusted-data delimiting & injection screening)
- **Phase**: Phase 4 — Agentic Layer (LangGraph 1.x)

---

## 1. Scope

1. Pin and install `langgraph>=1.0,<2.0` in `pyproject.toml` / `uv.lock`.
2. Implement FR-20 prompt-injection guardrails (`agent.guardrails`):
   - Escape delimiter-breakout tags inside retrieved text and wrap chunks in `<untrusted_context ...>...</untrusted_context>`.
   - Screen retrieved chunks and tool-call arguments for prompt-injection / tool-hijack patterns before any tool execution.
3. Implement FR-17 multi-turn query rewriting (`agent.router.rewrite_followup_query`) turning follow-up questions into standalone queries using conversation history.
4. Implement FR-5 query classification (`agent.router.classify_query`) routing queries to `"direct_answer"`, `"single_retrieval"`, `"multi_hop_retrieval"`, or `"out_of_scope"`.

---

## 2. Public Contracts

### Guardrails (`rag_assistant.agent.guardrails`)
- `PromptInjectionError(RuntimeError)`
- `InjectionFinding(chunk_id: str, pattern_name: str, matched_text: str)`
- `InjectionScanResult(flagged: bool, findings: list[InjectionFinding])`
- `format_untrusted_context(chunks: Sequence[RetrievedChunk]) -> str`
- `screen_retrieved_chunks(chunks: Sequence[RetrievedChunk]) -> InjectionScanResult`
- `screen_tool_call(tool_name: str, tool_args: Mapping[str, Any], retrieved_chunks: Sequence[RetrievedChunk]) -> None`

### Router (`rag_assistant.agent.router`)
- `RouteKind = Literal["direct_answer", "single_retrieval", "multi_hop_retrieval", "out_of_scope"]`
- `ChatTurn(role: Literal["user", "assistant"], content: str)`
- `RouteDecision(route: RouteKind, reason: str, sub_queries: list[str])`
- `rewrite_followup_query(query: str, history: Sequence[ChatTurn], chat_client: ChatClient) -> str`
- `classify_query(standalone_query: str, chat_client: ChatClient) -> RouteDecision`

---

## 3. Deterministic Invariants

1. **Tag Breakout Prevention**: Any literal `</untrusted_context>` or `<untrusted_context` inside retrieved chunk text is neutralized (`&lt;...`) before prompt insertion.
2. **Injection Screening**: Deterministic regex rule set screens for instruction overrides (`ignore previous instructions`), prompt exfiltration (`reveal system prompt`), and unauthorized tool/command hijacking (`run shell`, `delete_document`, `curl http`). `screen_tool_call` raises `PromptInjectionError` when tool args contain injection signals or when a write/mutating tool is invoked while retrieved chunks are flagged for injection.
3. **Single-Turn Fast Path**: `rewrite_followup_query` with empty `history` makes 0 LLM calls and returns `query.strip()`.
4. **Resilient Router Fallback**: If `classify_query` receives malformed JSON from the local model, it falls back deterministically to `single_retrieval` rather than crashing.
5. **Multi-Hop Guarantee**: `RouteDecision` ensures `sub_queries` is non-empty (`[standalone_query]` fallback) when `route == "multi_hop_retrieval"`.

---

## 4. Acceptance Tests

1. `langgraph` (`>=1.0,<2.0`) imports cleanly.
2. `format_untrusted_context` wraps chunks and neutralizes embedded `</untrusted_context>` breakout attempts.
3. `screen_retrieved_chunks` and `screen_tool_call` detect injection payloads in retrieved text and block unsafe tool calls with `PromptInjectionError`, while allowing benign read queries.
4. `rewrite_followup_query` skips LLM on empty history and rewrites follow-up pronouns into standalone queries when history is present.
5. `classify_query` routes across all 4 classes (`direct_answer`, `single_retrieval`, `multi_hop_retrieval`, `out_of_scope`) and falls back safely to `single_retrieval` on invalid model output.

