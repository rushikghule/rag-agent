"""Retriever service abstractions supporting dense, keyword, and hybrid RRF modes (FR-4 / FR-15)."""

from __future__ import annotations

import logging
import time
from typing import Protocol

from rag_assistant.config import (
    AppSettings,
    IndexMetadataStore,
    RetrievalMode,
    assert_index_compatible,
    validate_embedder_settings,
)
from rag_assistant.retrieve.models import MetadataFilter, RetrievedChunk
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex, VectorIndex
from rag_assistant.retrieve.reranker import ChunkReranker, build_reranker
from rag_assistant.retrieve.sparse import compute_sparse_vector

logger = logging.getLogger(__name__)


class QueryEmbedder(Protocol):
    """Protocol for embedding query strings."""

    @property
    def model_name(self) -> str:
        """Embedding model identifier."""
        ...

    @property
    def dimension(self) -> int:
        """Embedding vector dimension."""
        ...

    def embed_query(self, text: str) -> list[float]:
        """Embed a single query string."""
        ...


class QueryRetriever(Protocol):
    """Protocol for chunk retrievers."""

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks relevant to ``query``."""
        ...


class QdrantRetriever:
    """Configurable dense, keyword, and hybrid RRF retriever with optional reranking."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        embedder: QueryEmbedder | None = None,
        vector_index: VectorIndex | None = None,
        reranker: ChunkReranker | None = None,
        default_mode: RetrievalMode | None = None,
    ) -> None:
        if embedder is not None:
            validate_embedder_settings(
                model_name=embedder.model_name,
                dimension=embedder.dimension,
                settings=settings,
            )
        self._settings = settings
        self._embedder = embedder
        self._default_mode: RetrievalMode = default_mode or settings.retrieval.mode
        self._reranker = (
            reranker if reranker is not None else build_reranker(settings.retrieval.reranker)
        )
        self._index: VectorIndex = vector_index or QdrantVectorIndex(
            qdrant_path=settings.storage.qdrant_path,
            collection_name=settings.storage.collection_name,
            embedding_dimension=settings.ollama.embedding_dimension,
        )

    def _require_embedder(self) -> QueryEmbedder:
        if self._embedder is None:
            raise ValueError(
                f"Retrieval mode '{self._default_mode}' requires an embedder instance."
            )
        return self._embedder

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        candidate_k: int | None = None,
        score_threshold: float | None = None,
        mode: RetrievalMode | None = None,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks using dense, keyword, or hybrid RRF mode."""
        if not query.strip():
            raise ValueError("Query must not be empty")

        t0 = time.monotonic()
        meta = IndexMetadataStore(
            self._settings.storage.qdrant_path,
            self._settings.storage.collection_name,
        ).read()
        if meta is not None:
            assert_index_compatible(meta, self._settings)

        resolved_mode = mode or self._default_mode
        resolved_top_k = top_k if top_k is not None else self._settings.retrieval.top_k
        resolved_candidate_k = (
            candidate_k if candidate_k is not None else self._settings.retrieval.candidate_k
        )
        resolved_threshold = (
            score_threshold
            if score_threshold is not None
            else self._settings.retrieval.score_threshold
        )

        fetch_k = (
            max(resolved_top_k, resolved_candidate_k)
            if self._reranker is not None
            else resolved_top_k
        )
        qdrant_threshold = 0.0 if self._reranker is not None else resolved_threshold

        if resolved_mode == "keyword":
            sparse_idx, sparse_val = compute_sparse_vector(query)
            chunks = self._index.search_sparse(
                sparse_idx,
                sparse_val,
                top_k=fetch_k,
                score_threshold=qdrant_threshold,
                filters=filters,
            )
        elif resolved_mode == "dense":
            query_vector = self._require_embedder().embed_query(query)
            chunks = self._index.search_dense(
                query_vector,
                top_k=fetch_k,
                score_threshold=qdrant_threshold,
                filters=filters,
            )
        elif resolved_mode == "hybrid":
            query_vector = self._require_embedder().embed_query(query)
            sparse_idx, sparse_val = compute_sparse_vector(query)
            chunks = self._index.search_hybrid(
                query_vector,
                sparse_idx,
                sparse_val,
                candidate_k=max(resolved_candidate_k, fetch_k),
                top_k=fetch_k,
                score_threshold=qdrant_threshold,
                filters=filters,
            )
        else:
            raise ValueError(f"Unsupported retrieval mode: {resolved_mode}")

        if self._reranker is not None and chunks:
            chunks = self._reranker.rerank(query, chunks, top_k=resolved_top_k)
            if resolved_threshold > 0.0:
                chunks = [chunk for chunk in chunks if chunk.score >= resolved_threshold]

        final_chunks = chunks[:resolved_top_k]
        logger.info(
            "retrieve mode=%s hits=%d elapsed_ms=%.1f",
            resolved_mode,
            len(final_chunks),
            (time.monotonic() - t0) * 1000.0,
        )
        return final_chunks


class DenseRetriever(QdrantRetriever):
    """Backwards-compatible alias defaulting to dense retrieval mode."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        embedder: QueryEmbedder,
        vector_index: VectorIndex | None = None,
    ) -> None:
        super().__init__(
            settings,
            embedder=embedder,
            vector_index=vector_index,
            default_mode="dense",
        )
