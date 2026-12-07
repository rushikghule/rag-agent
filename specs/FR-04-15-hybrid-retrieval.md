# Spec 07: FR-4 & FR-15 — Dense, Keyword, Hybrid RRF Retrieval & Optional Reranker

- **Functional Requirements**: FR-4 (selectable `dense`, `keyword`, `hybrid`), FR-15 (dense + sparse prefetch merged with RRF, configurable `candidate_k` and `top_k`)
- **Phase**: Phase 3 — Retrieval Quality

---

## 1. Scope

1. Extend `QdrantVectorIndex` with `search_sparse` (keyword/sparse mode) and `search_hybrid` (dense + sparse `Prefetch` merged via `Fusion.RRF`).
2. Add optional deterministic `LexicalOverlapReranker` behind a `ChunkReranker` protocol and `retrieval.reranker` config setting (`"none" | "lexical"`).
3. Implement unified `QdrantRetriever` dispatching across `dense`, `keyword`, and `hybrid` modes using configuration defaults (`RetrievalSettings`) or per-call overrides.
4. Wire `QdrantRetriever` into `rag-assistant ask`.

---

## 2. Config & Retrieval Contracts

### Config (`RetrievalSettings`)
- `mode: Literal["dense", "keyword", "hybrid"] = "hybrid"`
- `candidate_k: int = 20`
- `top_k: int = 5`
- `score_threshold: float = 0.0`
- `reranker: Literal["none", "lexical"] = "none"`

### `QdrantVectorIndex` (`retrieve.qdrant_store`)
- `search_dense(query_vector, *, top_k, score_threshold=0.0) -> list[RetrievedChunk]`
- `search_sparse(sparse_indices, sparse_values, *, top_k, score_threshold=0.0) -> list[RetrievedChunk]`
- `search_hybrid(query_vector, sparse_indices, sparse_values, *, candidate_k, top_k, score_threshold=0.0) -> list[RetrievedChunk]`

### `ChunkReranker` & `LexicalOverlapReranker` (`retrieve.reranker`)
- `rerank(query: str, chunks: Sequence[RetrievedChunk], *, top_k: int) -> list[RetrievedChunk]`
- `LexicalOverlapReranker`: deterministically scores `0.6 * normalized_retrieval_score + 0.3 * token_overlap_ratio + 0.1 * exact_phrase_bonus`, preserving tie-break order and slicing to `top_k`.

### `QdrantRetriever` (`retrieve.retriever`)
- `retrieve(query, *, top_k=None, candidate_k=None, score_threshold=None, mode=None) -> list[RetrievedChunk]`
- Enforces non-empty query, `IndexMetadata` compatibility, and `embedder` settings compatibility (for `dense` and `hybrid`).
- In `keyword` mode, does not require calling `embed_query`.
- When reranker is active, retrieves `max(top_k, candidate_k)` candidates, reranks to `top_k`, and filters by `score_threshold`.

---

## 3. Acceptance Tests

1. `QdrantRetriever` in `"keyword"` mode retrieves exact lexical matches even when dense vectors point orthogonally, without calling `embed_query`.
2. `QdrantRetriever` in `"dense"` mode matches semantic vectors even without lexical overlap.
3. `QdrantRetriever` in `"hybrid"` mode merges dense and sparse rankings via Qdrant RRF and respects configurable `candidate_k` and `top_k`.
4. `LexicalOverlapReranker` promotes chunks with higher query term/phrase coverage and obeys `top_k`.
5. `QdrantRetriever` with `reranker="lexical"` fetches `candidate_k` candidates, reranks to `top_k`, and enforces `score_threshold`.
6. `DenseRetriever` remains compatible as a `"dense"` specialization.

