"""Embedded Qdrant vector store adapter for dense, sparse, and hybrid indexing (FR-4 / FR-15)."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Protocol

from qdrant_client import QdrantClient, models

from rag_assistant.config.index_metadata import (
    DENSE_VECTOR_NAME,
    SPARSE_VECTOR_NAME,
    chunk_point_id,
    date_to_int,
)
from rag_assistant.retrieve.models import MetadataFilter, RetrievedChunk

if TYPE_CHECKING:
    from rag_assistant.ingest.models import DocumentChunk


def build_qdrant_filter(filters: MetadataFilter | None) -> models.Filter | None:
    """Translate MetadataFilter into a Qdrant Filter, or return None when empty."""
    if filters is None or filters.is_empty():
        return None

    conditions: list[models.Condition] = []
    if filters.sources:
        conditions.append(
            models.FieldCondition(
                key="source",
                match=models.MatchAny(any=list(filters.sources)),
            )
        )
    if filters.doc_types:
        conditions.append(
            models.FieldCondition(
                key="doc_type",
                match=models.MatchAny(any=list(filters.doc_types)),
            )
        )
    if filters.tags:
        conditions.append(
            models.FieldCondition(
                key="tags",
                match=models.MatchAny(any=list(filters.tags)),
            )
        )
    if filters.date_from is not None or filters.date_to is not None:
        conditions.append(
            models.FieldCondition(
                key="doc_date_int",
                range=models.Range(
                    gte=date_to_int(filters.date_from) if filters.date_from is not None else None,
                    lte=date_to_int(filters.date_to) if filters.date_to is not None else None,
                ),
            )
        )

    return models.Filter(must=conditions) if conditions else None


class VectorIndex(Protocol):
    """Abstract vector index interface used by ingestion and retrieval."""

    def ensure_ready(self) -> None:
        """Ensure the underlying collection exists with expected schema."""
        ...

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[tuple[list[int], list[float]]],
    ) -> None:
        """Insert or update chunk vectors and payloads."""
        ...

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        """Delete vectors associated with the given ``chunk_ids``."""
        ...

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks by dense cosine similarity."""
        ...

    def search_sparse(
        self,
        sparse_indices: Sequence[int],
        sparse_values: Sequence[float],
        *,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks by sparse keyword vector."""
        ...

    def search_hybrid(
        self,
        query_vector: Sequence[float],
        sparse_indices: Sequence[int],
        sparse_values: Sequence[float],
        *,
        candidate_k: int,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Search indexed chunks via dense+sparse prefetch merged with RRF."""
        ...

    def count(self) -> int:
        """Return total indexed point count."""
        ...


class QdrantVectorIndex:
    """Embedded Qdrant implementation supporting dense+sparse vectors and RRF fusion."""

    def __init__(
        self,
        qdrant_path: Path,
        collection_name: str,
        embedding_dimension: int,
    ) -> None:
        self._qdrant_path = qdrant_path
        self._collection_name = collection_name
        self._embedding_dimension = embedding_dimension

    def _open_client(self) -> QdrantClient:
        self._qdrant_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(self._qdrant_path))

    def ensure_ready(self) -> None:
        """Create the hybrid collection if it does not yet exist."""
        client = self._open_client()
        try:
            if client.collection_exists(collection_name=self._collection_name):
                return
            client.create_collection(
                collection_name=self._collection_name,
                vectors_config={
                    DENSE_VECTOR_NAME: models.VectorParams(
                        size=self._embedding_dimension,
                        distance=models.Distance.COSINE,
                    )
                },
                sparse_vectors_config={
                    SPARSE_VECTOR_NAME: models.SparseVectorParams(),
                },
            )
        finally:
            client.close()

    def upsert_chunks(
        self,
        chunks: Sequence[DocumentChunk],
        dense_vectors: Sequence[Sequence[float]],
        sparse_vectors: Sequence[tuple[list[int], list[float]]],
    ) -> None:
        """Upsert chunk dense/sparse vectors and metadata payloads into Qdrant."""
        if not chunks:
            return
        if not (len(chunks) == len(dense_vectors) == len(sparse_vectors)):
            raise ValueError("chunks, dense_vectors, and sparse_vectors must have equal length")

        points: list[models.PointStruct] = []
        for chunk, dense, (sparse_idx, sparse_val) in zip(
            chunks, dense_vectors, sparse_vectors, strict=True
        ):
            if len(dense) != self._embedding_dimension:
                raise ValueError(
                    f"Dense vector dimension {len(dense)} != expected {self._embedding_dimension}"
                )
            payload = chunk.model_dump(mode="json")
            points.append(
                models.PointStruct(
                    id=chunk_point_id(chunk.chunk_id),
                    vector={
                        DENSE_VECTOR_NAME: list(dense),
                        SPARSE_VECTOR_NAME: models.SparseVector(
                            indices=list(sparse_idx),
                            values=list(sparse_val),
                        ),
                    },
                    payload=payload,
                )
            )

        client = self._open_client()
        try:
            client.upsert(collection_name=self._collection_name, points=points)
        finally:
            client.close()

    def delete_chunks(self, chunk_ids: Sequence[str]) -> None:
        """Delete Qdrant points matching ``chunk_ids``."""
        if not chunk_ids:
            return
        point_ids = [chunk_point_id(cid) for cid in chunk_ids]
        client = self._open_client()
        try:
            if not client.collection_exists(collection_name=self._collection_name):
                return
            client.delete(
                collection_name=self._collection_name,
                points_selector=models.PointIdsList(points=point_ids),
            )
        finally:
            client.close()

    def count(self) -> int:
        """Return number of indexed chunks in the collection."""
        client = self._open_client()
        try:
            if not client.collection_exists(collection_name=self._collection_name):
                return 0
            return int(client.count(collection_name=self._collection_name).count)
        finally:
            client.close()

    def _validate_dense_dim(self, query_vector: Sequence[float]) -> None:
        if len(query_vector) != self._embedding_dimension:
            raise ValueError(
                f"Query vector dimension {len(query_vector)} != "
                f"expected {self._embedding_dimension}"
            )

    def _execute_query(
        self,
        *,
        query: Any,
        limit: int,
        score_threshold: float,
        using: str | None = None,
        prefetch: list[models.Prefetch] | None = None,
        query_filter: models.Filter | None = None,
    ) -> list[RetrievedChunk]:
        if limit < 1:
            raise ValueError("top_k must be >= 1")
        client = self._open_client()
        try:
            if not client.collection_exists(collection_name=self._collection_name):
                return []
            response = client.query_points(
                collection_name=self._collection_name,
                prefetch=prefetch,
                query=query,
                using=using,
                query_filter=query_filter,
                limit=limit,
                score_threshold=score_threshold if score_threshold > 0.0 else None,
                with_payload=True,
            )
            return [
                RetrievedChunk.from_payload(point.payload or {}, point.score)
                for point in response.points
            ]
        finally:
            client.close()

    def search_dense(
        self,
        query_vector: Sequence[float],
        *,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks ordered by descending dense cosine similarity."""
        self._validate_dense_dim(query_vector)
        return self._execute_query(
            query=list(query_vector),
            using=DENSE_VECTOR_NAME,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=build_qdrant_filter(filters),
        )

    def search_sparse(
        self,
        sparse_indices: Sequence[int],
        sparse_values: Sequence[float],
        *,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks ordered by descending sparse keyword score."""
        if len(sparse_indices) != len(sparse_values):
            raise ValueError("sparse_indices and sparse_values must have equal length")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not sparse_indices:
            return []
        return self._execute_query(
            query=models.SparseVector(
                indices=list(sparse_indices),
                values=list(sparse_values),
            ),
            using=SPARSE_VECTOR_NAME,
            limit=top_k,
            score_threshold=score_threshold,
            query_filter=build_qdrant_filter(filters),
        )

    def search_hybrid(
        self,
        query_vector: Sequence[float],
        sparse_indices: Sequence[int],
        sparse_values: Sequence[float],
        *,
        candidate_k: int,
        top_k: int,
        score_threshold: float = 0.0,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        """Return top-k chunks fused from dense and sparse sub-queries using RRF."""
        self._validate_dense_dim(query_vector)
        if len(sparse_indices) != len(sparse_values):
            raise ValueError("sparse_indices and sparse_values must have equal length")
        if candidate_k < 1:
            raise ValueError("candidate_k must be >= 1")
        if top_k < 1:
            raise ValueError("top_k must be >= 1")

        if not sparse_indices:
            return self.search_dense(
                query_vector,
                top_k=top_k,
                score_threshold=score_threshold,
                filters=filters,
            )

        qdrant_filter = build_qdrant_filter(filters)
        prefetch = [
            models.Prefetch(
                query=list(query_vector),
                using=DENSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=candidate_k,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=list(sparse_indices),
                    values=list(sparse_values),
                ),
                using=SPARSE_VECTOR_NAME,
                filter=qdrant_filter,
                limit=candidate_k,
            ),
        ]
        return self._execute_query(
            query=models.FusionQuery(fusion=models.Fusion.RRF),
            prefetch=prefetch,
            query_filter=qdrant_filter,
            limit=top_k,
            score_threshold=score_threshold,
        )

    def list_chunk_ids(self) -> list[str]:
        """Return sorted chunk_ids currently stored in Qdrant (useful for verification/sync)."""
        client = self._open_client()
        try:
            if not client.collection_exists(collection_name=self._collection_name):
                return []
            chunk_ids: list[str] = []
            offset: object = None
            while True:
                records, offset = client.scroll(
                    collection_name=self._collection_name,
                    limit=256,
                    offset=offset,
                    with_payload=["chunk_id"],
                    with_vectors=False,
                )
                for record in records:
                    payload = record.payload or {}
                    if "chunk_id" in payload:
                        chunk_ids.append(str(payload["chunk_id"]))
                if offset is None:
                    break
            return sorted(chunk_ids)
        finally:
            client.close()

    def get_chunks(
        self,
        *,
        source: str | None = None,
        chunk_id: str | None = None,
        limit: int = 20,
    ) -> list[RetrievedChunk]:
        """Fetch stored chunks filtered by optional ``source`` and/or ``chunk_id``."""
        if limit < 1:
            raise ValueError("limit must be >= 1")
        conditions: list[models.Condition] = []
        if source is not None:
            conditions.append(
                models.FieldCondition(key="source", match=models.MatchValue(value=source))
            )
        if chunk_id is not None:
            conditions.append(
                models.FieldCondition(key="chunk_id", match=models.MatchValue(value=chunk_id))
            )
        scroll_filter = models.Filter(must=conditions) if conditions else None

        client = self._open_client()
        try:
            if not client.collection_exists(collection_name=self._collection_name):
                return []
            records, _ = client.scroll(
                collection_name=self._collection_name,
                scroll_filter=scroll_filter,
                limit=limit,
                with_payload=True,
                with_vectors=False,
            )
            chunks = [
                RetrievedChunk.from_payload(record.payload or {}, 1.0)
                for record in records
                if record.payload
            ]
            return sorted(chunks, key=lambda c: (c.source, c.chunk_id))
        finally:
            client.close()
