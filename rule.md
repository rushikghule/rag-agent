# Project Rules & Feedback Log — Local Agentic RAG Knowledge Assistant

> **Source of Truth**: [BRD - Local Agentic RAG Knowledge Assistant.docx](docs/BRD%20-%20Local%20Agentic%20RAG%20Knowledge%20Assistant.docx)
> **Methodology**: Deterministic Spec-Driven Development (SDD)

---

## 1. Locked Architecture & Design Decisions

| Area | Decision | Rationale / BRD Ref | Date |
| :--- | :--- | :--- | :--- |
| Language & Packaging | Python 3.11+ with `uv` (`uv.lock` pinned) | BO-5, NFR-3 | 2026-12-07 |
| Local LLM Generator | `qwen3.5:4b` via Ollama (`localhost:11434`) | Light profile (8–16 GB RAM), Sec 6 | 2026-12-07 |
| Local Embeddings | `qwen3-embedding:0.6b` (1024 dims) via Ollama | Normalized cosine, Sec 6 / App A | 2026-12-07 |
| Vector Store | Qdrant embedded/local mode (confirmed via Phase 1 RRF spike `Spec 00`) | FR-4, FR-15, App A | 2026-12-07 |
| Agent Orchestration | LangGraph 1.x (pinned) with checkpointer & `interrupt()` | FR-5..FR-8, FR-11, FR-21 | 2026-12-07 |
| Document Parsing | Docling (layout + OCR) with simple text/PDF fallback | FR-14 | 2026-12-07 |
| Tool Protocol | MCP spec `2026-07-28` | FR-9, Sec 6 | 2026-12-07 |
| API & UI | FastAPI + lightweight built-in HTML/JS SSE chat UI | FR-10, FR-22, Sec 6 | 2026-12-07 |
| Evaluation | Golden-set CLI (`recall@k`, `MRR`) + Ragas (local Ollama judge) | FR-12, FR-25 | 2026-12-07 |
| Delivery Sequence | Phase-ordered FR-by-FR specs; test, commit, and push per unit | User workflow requirement | 2026-12-07 |

---

## 2. Spec-Driven Development (SDD) Rules

1. **Spec Before Code**:
   - Every functional requirement or cohesive FR group starts with a spec file in `specs/` (e.g., `specs/FR-23-health-check.md`).
   - Each spec must define: scope & BRD traceability, configuration schema, exact input/output contracts, deterministic invariants, failure modes, and acceptance test cases.
   - Ask the user before implementing whenever a spec introduces an unreviewed design choice or external dependency.
2. **Deterministic Implementation & Testing**:
   - Keep packages modular under `src/rag_assistant/`: `config`, `ingest`, `retrieve`, `agent`, `mcp_server`, `eval`, `api`.
   - Write deterministic `pytest` unit tests for every spec (fixed seeds, mocked/fake LLM & vector adapters for offline CI, plus marked `integration` tests for live Ollama/Qdrant).
   - Never claim a step is complete until all relevant tests pass after the final edit.
3. **Commit & Push Discipline**:
   - Each completed and verified FR/spec unit gets its own clean commit referencing the spec/FR ID (e.g., `feat(FR-23): add startup health check for Ollama and Qdrant`) and is pushed to remote.
   - Never commit secrets, `.env` files, or large binary artifacts/indexes.
4. **Core Safety & Groundedness Invariants**:
   - **BO-1 / NFR-1**: Zero outbound network calls in the `local` profile.
   - **FR-3 / FR-24**: Index metadata must record embedding model name, vector dimension, and chunk settings; refuse to mix incompatible models.
   - **FR-18**: Every answer must pass schema validation; citations referencing non-retrieved chunk IDs or excerpts must be rejected.
   - **FR-20 / NFR-5**: Retrieved text is always delimited as untrusted data, never instructions; screen before any tool call triggered by retrieved content.

---

## 3. Feedback & Change Log

> Append every user correction, preference, or architectural update here so future turns never regress.

| Date | Source | Feedback / Rule Update | Status |
| :--- | :--- | :--- | :--- |
| 2026-12-07 | User | Follow BRD strictly using deterministic spec-driven development: build each FR, test it, commit, and push step-by-step. | Active |
| 2026-12-07 | User | Ask before building if design input is needed. | Active |
| 2026-12-07 | User | Maintain `rule.md` to track feedback and project rules. | Active |
| 2026-12-07 | User | Selected `qwen3.5:4b` + `qwen3-embedding:0.6b`, Qdrant embedded-first (with Phase 1 RRF spike), FastAPI + HTML/JS SSE UI, and phase-ordered FR-by-FR delivery. | Active |
| 2026-12-07 | User | Use `rag-agent/` as the Git repository root (`docs/` holds BRD) and enforce clean, standard Python code (strict type hints, docstrings, `ruff`, `pytest`). | Active |
| 2026-12-07 | User | Selected Option A for FR-14/FR-1: `pypdf` + native MD/TXT structural parser in core deps, `docling` as optional extra (`[project.optional-dependencies].docling`), automatic fallback to `FallbackParser`, and JSON content-hash manifest. | Active |
| 2026-12-07 | User | Selected `langgraph-checkpoint-sqlite` for FR-11/FR-21 persistent checkpointing and `interrupt()` HITL approval. | Active |
| 2026-12-12 | Runtime | Live `qwen3.5:4b` run timed out at 60s on `route` due to default thinking mode + CPU/laptop eval latency; set `ollama.think=false`, `ollama.timeout_seconds=120.0`, `agent.timeout_seconds=180.0`, and SSE `error` event handling. | Active |

