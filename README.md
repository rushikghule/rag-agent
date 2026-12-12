# Local Agentic RAG Knowledge Assistant

A local-first, privacy-preserving Retrieval-Augmented Generation (RAG) assistant built with **Ollama**, **embedded Qdrant**, **LangGraph 1.x**, **FastAPI**, and **MCP (`2026-07-28` / `mcp` 2.x)**. Every step is developed deterministically with written specifications under `specs/`.

---

## Key Capabilities

- **100% Local & Private (`local` / `eval` profiles)**: Loopback-enforced Ollama endpoints (`127.0.0.1:11434`), embedded disk-backed Qdrant, and a self-contained HTML/JS UI with zero external CDN assets.
- **Layout-Aware & Incremental Ingestion**: Docling parser (with OCR & table extraction via optional extra) + deterministic `FallbackParser` (`pypdf`, Markdown headings/tables, TXT), SHA-256 content-hash deduplication, `.meta.json` sidecars, and add/modify/delete corpus sync.
- **Hybrid Retrieval & Filtering**: Dense, keyword/sparse (`blake2b` log-TF), and Qdrant RRF hybrid fusion (`Prefetch` + `Fusion.RRF`), optional `LexicalOverlapReranker`, and metadata filters (`source`, `doc_type`, `date`, `tag`).
- **Agentic Workflow (LangGraph 1.x)**: Multi-turn standalone query rewriting, 4-way query router (`direct_answer`, `single_retrieval`, `multi_hop_retrieval`, `out_of_scope`), relevance grading with bounded query-rewrite retries, claim-level verification, calibrated refusals, per-query step/timeout/token budgets, and step-level observability traces.
- **Safety & Governance**: `<untrusted_context>` delimiter escaping + prompt-injection screening (`screen_tool_call`), SQLite session checkpointing (`thread_id`), and `interrupt()` human-in-the-loop approval for sensitive actions (`delete_document`, `reindex_corpus`, `write_tool`).
- **MCP & Evaluation**: Least-privilege read-only `stdio` MCP server, golden-set evaluation CLI (`recall@k`, `MRR`, local judge metrics, latency reporting, CI regression gate), and user ratings with golden-set promotion.

---

## Architecture

```mermaid
flowchart LR
    U["User (CLI / Web UI / MCP Client)"] --> API["FastAPI + SSE UI / CLI / MCP Server"]
    API --> AG["LangGraph Agent (Contextualize -> Route -> Retrieve -> Grade -> Rewrite -> Generate -> Verify)"]
    AG --> CP["SQLite Checkpointer & HITL interrupt()"]
    AG --> RET["QdrantRetriever (Dense / Keyword / Hybrid RRF + Filters)"]
    ING["Ingestion Pipeline (Docling / Fallback -> Chunker -> SHA-256 Sync)"] --> RET
    RET --> QD["Embedded Qdrant (dense + sparse)"]
    AG --> OL["Local Ollama (qwen3.5:4b + qwen3-embedding:0.6b)"]
    EV["Eval Harness (recall@k, MRR, Local Judge, Baseline Gate)"] --> AG
```

---

## Quickstart (Single-Session Setup)

### 1. Prerequisites
- Python `3.11+`
- [`uv`](https://docs.astral.sh/uv/)
- [Ollama](https://ollama.com/) running locally

### 2. Install Dependencies & Pull Local Models
```bash
uv sync
# Optional: enable Docling OCR/layout parser
# uv sync --extra docling

ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

### 3. Verify Runtime Health
```bash
uv run rag-assistant health --profile local
```

### 4. Ingest Documents & Ask Questions
Place `.pdf`, `.md`, or `.txt` files (and optional `<file>.meta.json` sidecars like `{"date": "2026-12-01", "tags": ["policy"]}`) into `data/corpus/`:
```bash
uv run rag-assistant ingest --profile local
uv run rag-assistant ask "What are the local privacy rules?" --profile local --thread-id demo-1 --trace
```

### 5. Launch Web UI & API Server
```bash
uv run rag-assistant serve --profile local --host 127.0.0.1 --port 8000
```
Open `http://127.0.0.1:8000` for streaming SSE answers, clickable citations, corpus upload/management, HITL approval modals, and answer ratings.

### 6. Run MCP Server (`stdio`)
```bash
uv run rag-assistant mcp --profile local
```
Exposed read-only tools: `search_knowledge_base`, `list_corpus_documents`, `get_document_excerpt`, and `health_status`.

### 7. Run Evaluation Suite & Regression Gate
```bash
uv run rag-assistant eval --profile eval --golden-set path/to/golden.json --baseline-file path/to/baseline.json --update-baseline
uv run rag-assistant eval --profile eval --golden-set path/to/golden.json --baseline-file path/to/baseline.json
```

---

## Configuration Profiles

Profiles live in `configs/local.toml`, `configs/dev.toml`, and `configs/eval.toml`, overridable via `RAG_*` environment variables (e.g., `RAG_RETRIEVAL__TOP_K=8`):

```bash
uv run rag-assistant config show --profile local
uv run rag-assistant reindex --profile local --yes
uv run rag-assistant delete-doc old_notes.md --profile local --yes
```

---

## Performance Tuning (Latency)

The `local` profile ships in **fast mode** (`[agent] mode = "fast"`): one LLM call per query
instead of five.

| Step | `thorough` mode (dev/eval default) | `fast` mode (local profile) |
|---|---|---|
| contextualize | LLM rewrite when history exists | LLM rewrite only for pronoun/short follow-ups |
| route | LLM classifier | Rules: greeting -> direct answer, else single retrieval |
| grade | LLM relevance grader | Retrieval-score selection (`fast_max_chunks`, `fast_relative_score`) |
| generate | JSON with verbatim excerpts | Compact text with `[n]` markers; citations built in code |
| verify | LLM claim verifier | Lexical check: numbers must appear in cited chunks, word overlap >= `fast_min_overlap` |

Other latency settings in `configs/local.toml`: `num_predict` (caps answer length), `num_ctx`
(context window), `warm_on_startup` (loads both models when `serve` starts), `max_retries = 0`
and `timeout_seconds = 60`.

Decoding speed is the main bottleneck. Run `ollama ps` and confirm the PROCESSOR column shows
`100% GPU`. If decoding stays below roughly 10 tokens/s, even one LLM call will exceed 20 s;
use a smaller model tag or faster hardware.

Trade-offs: fast mode cannot detect retrieved-but-irrelevant text, and lexical verification is
weaker than an LLM claim check. Calibrate `evidence_score_threshold` and `fast_min_overlap` on
your golden set, and run evaluation with `mode = "thorough"` (the `eval` profile default).

## Development & Testing

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest -v
```

All functional requirements are documented in `specs/` and traced in `rule.md`.

