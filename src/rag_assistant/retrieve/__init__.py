"""Dense, sparse, and hybrid retrieval services."""

from __future__ import annotations

from rag_assistant.retrieve.models import RetrievedChunk
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex, VectorIndex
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
    "QdrantRetriever",
    "QdrantVectorIndex",
    "QueryEmbedder",
    "QueryRetriever",
    "RetrievedChunk",
    "VectorIndex",
    "build_reranker",
    "compute_sparse_vector",
]
