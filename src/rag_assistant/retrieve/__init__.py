"""Dense, sparse, and hybrid retrieval services."""

from __future__ import annotations

from rag_assistant.retrieve.models import MetadataFilter, RetrievedChunk
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex, VectorIndex, build_qdrant_filter
from rag_assistant.retrieve.reranker import (
    ChunkReranker,
    LexicalOverlapReranker,
    build_reranker,
)
from rag_assistant.retrieve.retriever import (
    DenseRetriever,
    QdrantRetriever,
    QueryEmbedder,
    QueryRetriever,
)
from rag_assistant.retrieve.sparse import compute_sparse_vector

__all__ = [
    "ChunkReranker",
    "DenseRetriever",
    "LexicalOverlapReranker",
    "MetadataFilter",
    "QdrantRetriever",
    "QdrantVectorIndex",
    "QueryEmbedder",
    "QueryRetriever",
    "RetrievedChunk",
    "VectorIndex",
    "build_qdrant_filter",
    "build_reranker",
    "compute_sparse_vector",
]
