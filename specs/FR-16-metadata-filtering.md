# Spec 08: FR-16 — Metadata Filtering on Retrieval

- **Functional Requirement**: FR-16 (`source`, `doc_type`, `date`, `tag`)
- **Phase**: Phase 3 — Retrieval Quality

---

## 1. Scope

1. Enrich `DocumentChunk` and `RetrievedChunk` payloads with `doc_date` (`YYYY-MM-DD`), `doc_date_int` (`YYYYMMDD`), and `tags: list[str]`.
2. Support optional `<filename>.meta.json` sidecar files (`{"date": "YYYY-MM-DD", "tags": [...]}`), defaulting `doc_date` to the file's UTC modification date when absent, and include sidecar changes in corpus sync fingerprinting.
3. Define `MetadataFilter` (`sources`, `doc_types`, `date_from`, `date_to`, `tags`) and translate it into Qdrant `models.Filter` conditions across `dense`, `keyword`, and `hybrid` retrieval (including inside `Prefetch` sub-queries).
4. Expose `--source`, `--doc-type`, `--tag`, `--date-from`, and `--date-to` on `rag-assistant ask`.

---

## 2. Contracts

### Sidecar & Chunk Metadata (`ingest`)
- `DocumentMetaSidecar(date: date | None = None, tags: list[str] = [])`
- `DocumentChunk` & `RetrievedChunk` fields: `doc_date: date | None = None`, `doc_date_int: int | None = None`, `tags: list[str] = []`
- Helper `date_to_int(value: date) -> int`: `value.year * 10000 + value.month * 100 + value.day`.

### `MetadataFilter` (`retrieve.models`)
- `sources: list[str] | None = None`
- `doc_types: list[DocType] | None = None`
- `date_from: date | None = None`
- `date_to: date | None = None`
- `tags: list[str] | None = None`
- Invariant: if both `date_from` and `date_to` are provided, `date_from <= date_to` (else `ValidationError`).

### Filter Semantics (`build_qdrant_filter`)
- Logical `AND` across all non-empty filter dimensions.
- Within `sources`, `doc_types`, and `tags`: `MatchAny` (chunk matches if its value/tags intersect the requested list).
- Date range: `doc_date_int` within `[date_to_int(date_from), date_to_int(date_to)]` inclusive.

---

## 3. Acceptance Tests

1. Sidecar `.meta.json` loads `date` and `tags`; modifying a sidecar triggers re-indexing during `sync_corpus`.
2. `MetadataFilter` validates `date_from <= date_to`.
3. `QdrantRetriever` filters accurately by `sources`, `doc_types`, `tags`, `date_from`/`date_to`, and combined multi-field filters across `dense`, `keyword`, and `hybrid` modes.
4. `hybrid` mode with `candidate_k=1` and a filter still returns matching filtered chunks (proving filter is applied inside `Prefetch` before `candidate_k` truncation).
5. CLI `rag-assistant ask` parses filter flags cleanly and passes `MetadataFilter` into `answer_question`.

