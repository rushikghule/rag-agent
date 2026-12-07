"""Retriever service abstractions and baseline dense retriever (FR-4)."""

from __future__ import annotations

from typing import Protocol

from rag_assistant.config import (
    AppSettings,
    IndexMetadataStore,
    assert_index_compatible,
    validate_embedder_settings,
)
from rag_assistant.retrieve.models import RetrievedChunk
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex, VectorIndex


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
    ) -> list[RetrievedChunk]:
        """Retrieve ranked chunks relevant to ``query``."""
        ...


class DenseRetriever:
    """Baseline dense cosine-similarity retriever backed by embedded Qdrant."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        embedder: QueryEmbedder,
        vector_index: VectorIndex | None = None,
    ) -> None:
        validate_embedder_settings(
            model_name=embedder.model_name,
            dimension=embedder.dimension,
            settings=settings,
        )
        self._settings = settings
        self._embedder = embedder
        self._index: VectorIndex = vector_index or QdrantVectorIndex(
            qdrant_path=settings.storage.qdrant_path,
            collection_name=settings.storage.collection_name,
            embedding_dimension=settings.ollama.embedding_dimension,
        )

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        """Validate index compatibility, embed ``query``, and return top-k dense hits."""
        if not query.strip():
            raise ValueError("Query must not be empty")

        meta = IndexMetadataStore(
            self._settings.storage.qdrant_path,
            self._settings.storage.collection_name,
        ).read()
        if meta is not None:
            assert_index_compatible(meta, self._settings)

        resolved_top_k = top_k if top_k is not None else self._settings.retrieval.top_k
        resolved_threshold = (
            score_threshold
            if score_threshold is not None
            else self._settings.retrieval.score_threshold
        )
        query_vector = self._embedder.embed_query(query)
        return self._index.search_dense(
            query_vector,
            top_k=resolved_top_k,
            score_threshold=resolved_threshold,
        )
