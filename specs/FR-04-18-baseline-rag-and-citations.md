# Spec 06: FR-4 (Baseline Dense) & FR-18 — Dense Retrieval, Citation Schema & Baseline RAG

- **Functional Requirements**: FR-4 (dense mode), FR-18 (validated response schema & citation rejection), BO-2 (100% cited answers or explicit refusal)
- **Phase**: Phase 2 — Baseline RAG

---

## 1. Scope

1. Implement dense vector retrieval (`DenseRetriever` + `QdrantVectorIndex.search_dense`) enforcing `IndexMetadata` and `DenseEmbedder` compatibility before querying.
2. Define and enforce the FR-18 response schema (`RagResponse`, `Citation`) and deterministic citation grounding validator (`validate_citations`).
3. Implement `OllamaChatClient` (`/api/chat`, `temperature=0.0`, `seed=42`, structured JSON output) and baseline `answer_question(...)` pipeline wrapping retrieved chunks as untrusted delimited context.
4. Expose `rag-assistant ask "<question>"` in the CLI.

---

## 2. Retrieval Contract (`rag_assistant.retrieve`)

- `RetrievedChunk`: `chunk_id`, `text`, `score`, `source`, `doc_type`, `page`, `section`, `has_table`, `updated_at`, `tags`.
- `QueryRetriever` Protocol: `retrieve(query: str, *, top_k: int | None = None, score_threshold: float | None = None) -> list[RetrievedChunk]`.
- `DenseRetriever(settings, *, embedder, vector_index=None)`:
  - Validates `embedder` settings and persisted `IndexMetadata` (raising `IndexCompatibilityError` on mismatch).
  - Returns `[]` cleanly if collection does not exist yet.
  - Embeds query via `embedder.embed_query(query)` and searches Qdrant dense vectors up to `top_k` (`settings.retrieval.top_k` default) filtered by `score_threshold` (`settings.retrieval.score_threshold` default).

---

## 3. Response & Citation Contract (`rag_assistant.agent.schemas`)

- `Citation(document: str, page: int | None = None, chunk_id: str, supporting_excerpt: str)`
- `RagResponse(answer: str, citations: list[Citation] = [], declined: bool = False, refusal_reason: str | None = None)`
  - If `declined is True`: `refusal_reason` must be non-empty.
  - If `declined is False`: `answer` must be non-empty and `refusal_reason` must be `None`.
- `validate_citations(response, retrieved_chunks, *, require_citations=True) -> RagResponse`:
  - Raises `CitationValidationError` when:
    1. `not response.declined` and `require_citations` and `len(response.citations) == 0`.
    2. Any citation's `chunk_id` is not present in `retrieved_chunks`.
    3. Any citation's `document` does not match the retrieved chunk's `source`.
    4. Any citation's whitespace-normalized `supporting_excerpt` is empty or is not a substring of the retrieved chunk's whitespace-normalized `text`.

---

## 4. Baseline RAG & CLI Contract (`rag_assistant.agent.baseline`, `rag_assistant.cli`)

- `answer_question(question, settings, *, retriever, chat_client) -> RagResponse`:
  - Rejects empty question with `ValueError`.
  - Declines deterministically when `retriever.retrieve(question)` returns empty.
  - Passes retrieved chunks delimited as `<untrusted_context ...>...</untrusted_context>` to `chat_client`.
  - Validates model JSON against `RagResponse` and `validate_citations`. Allows 1 repair retry on malformed JSON or citation mismatch; if still invalid, returns an explicit refusal (`declined=True`, `refusal_reason` recorded).
- `rag-assistant ask "<question>" [--profile local|dev|eval] [--config-dir <path>] [--skip-health-check]`:
  - Prints `RagResponse` JSON and exits `0` (or `1` on startup/embedding/chat runtime errors).

---

## 5. Acceptance Tests

1. `DenseRetriever` retrieves top-k chunks ordered by descending cosine score and enforces `score_threshold` and `IndexCompatibilityError`.
2. `validate_citations` accepts valid verbatim/whitespace-normalized excerpts and rejects fabricated `chunk_id`, mismatched `document`, fabricated `supporting_excerpt`, or missing citations on non-declined responses.
3. `OllamaChatClient` calls `/api/chat` with `temperature`, `seed`, `format`, and raises `ChatGenerationError` on HTTP/malformed faults.
4. `answer_question` returns cited answers when evidence supports them, repairs a single bad citation when fixed on retry, and refuses cleanly when evidence is empty or citations remain invalid.
5. CLI `rag-assistant ask` prints valid `RagResponse` JSON.

