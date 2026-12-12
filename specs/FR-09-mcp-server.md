# Spec 12: FR-9 — Least-Privilege MCP Server

- **Functional Requirement**: FR-9 (MCP server exposing retrieval and document tools)
- **Non-Functional Requirements**: NFR-5 (least privilege & prompt-injection awareness), Section 6 (MCP spec `2026-07-28`)
- **Phase**: Phase 5 — Tooling & Persistence

---

## 1. Scope

1. Add official `mcp` Python SDK (`mcp>=2.0,<3.0`) and implement `create_mcp_server(settings, ...)` using `MCPServer`.
2. Expose four strictly read-only, least-privilege tools:
   - `search_knowledge_base`: hybrid/dense/keyword search with `MetadataFilter` (`source`, `doc_type`, `tag`, `date_from`, `date_to`).
   - `list_corpus_documents`: list indexed corpus entries and chunk counts from `IngestionManifest`.
   - `get_document_excerpt`: retrieve stored chunk(s) by `source` and optional `chunk_id` with path-traversal protection.
   - `health_status`: run `run_health_check` and return structured JSON.
3. Screen every tool invocation with `screen_tool_call` (FR-20) and never expose destructive write/delete/shell tools over MCP.
4. Expose `rag-assistant mcp [--profile local|dev|eval] [--config-dir <path>]` over `stdio` transport.

---

## 2. Deterministic Invariants

1. **Least Privilege**: Exactly 4 read-only tools are registered (`search_knowledge_base`, `list_corpus_documents`, `get_document_excerpt`, `health_status`).
2. **Path Safety**: `get_document_excerpt` rejects relative traversal (`..`) or absolute paths outside `corpus_dir`.
3. **Injection Defense**: Tool arguments containing injection payloads raise `PromptInjectionError` / fail tool call before querying. Retrieved chunks are scanned with `screen_retrieved_chunks` and tagged `injection_flagged`.
4. **Protocol Compliance**: External MCP `ClientSession` can `initialize()`, `list_tools()`, and `call_tool(...)` over standard MCP JSON-RPC streams.

---

## 3. Acceptance Tests (`tests/test_mcp_server.py`)

1. MCP `ClientSession.list_tools()` lists exactly the 4 read-only tools with schemas.
2. `call_tool("search_knowledge_base", ...)` retrieves hybrid hits and respects metadata filters.
3. `call_tool("list_corpus_documents", ...)` returns indexed documents sorted by source.
4. `call_tool("get_document_excerpt", ...)` returns chunks for a source/chunk_id and rejects `../` traversal.
5. `call_tool("health_status", ...)` returns `HealthReport` JSON.
6. Prompt-injected arguments in `search_knowledge_base` are blocked cleanly.

