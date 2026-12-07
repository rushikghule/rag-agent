"""Embedded Qdrant RRF hybrid-fusion spike (Spec 00 / BRD Appendix A)."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path

from qdrant_client import QdrantClient, models

from rag_assistant.config.index_metadata import DENSE_VECTOR_NAME, SPARSE_VECTOR_NAME
from rag_assistant.ingest.models import chunk_point_id

DEFAULT_COLLECTION = "rrf_spike"


@dataclass(frozen=True, slots=True)
class SpikeDocument:
    """In-memory document chunk with precomputed dense and sparse vectors."""

    chunk_id: str
    text: str
    dense_vector: list[float]
    sparse_indices: list[int]
    sparse_values: list[float]
    metadata: dict[str, object] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SpikeHit:
    """Ranked retrieval hit returned by the embedded Qdrant RRF spike."""

    chunk_id: str
    score: float
    text: str
    metadata: dict[str, object]


def _validate_inputs(
    documents: Sequence[SpikeDocument],
    query_dense: Sequence[float],
    query_sparse_indices: Sequence[int],
    query_sparse_values: Sequence[float],
    candidate_k: int,
    top_k: int,
) -> int:
    """Validate spike inputs and return the dense vector dimension."""
    if not documents:
        raise ValueError("documents must not be empty")
    if candidate_k < 1:
        raise ValueError("candidate_k must be >= 1")
    if top_k < 1:
        raise ValueError("top_k must be >= 1")

    dim = len(documents[0].dense_vector)
    if dim == 0:
        raise ValueError("dense_vector dimension must be >= 1")
    if len(query_dense) != dim:
        raise ValueError(
            f"query_dense dimension {len(query_dense)} does not match document dimension {dim}"
        )
    if len(query_sparse_indices) != len(query_sparse_values):
        raise ValueError("query_sparse_indices and query_sparse_values must have equal length")

    for doc in documents:
        if len(doc.dense_vector) != dim:
            raise ValueError(
                f"document '{doc.chunk_id}' dense dimension {len(doc.dense_vector)} != {dim}"
            )
        if len(doc.sparse_indices) != len(doc.sparse_values):
            raise ValueError(
                f"document '{doc.chunk_id}' sparse_indices and sparse_values must have equal length"
            )

    return dim


def _create_client(storage_path: Path | None) -> QdrantClient:
    """Create an embedded Qdrant client in memory or backed by a local directory."""
    if storage_path is None:
        return QdrantClient(location=":memory:")
    return QdrantClient(path=str(storage_path))


def _ensure_collection(client: QdrantClient, collection_name: str, dense_dim: int) -> None:
    """Create the hybrid dense+sparse collection if it does not yet exist."""
    if client.collection_exists(collection_name=collection_name):
        return
    client.create_collection(
        collection_name=collection_name,
        vectors_config={
            DENSE_VECTOR_NAME: models.VectorParams(
                size=dense_dim,
                distance=models.Distance.COSINE,
            )
        },
        sparse_vectors_config={
            SPARSE_VECTOR_NAME: models.SparseVectorParams(),
        },
    )


def _to_point(doc: SpikeDocument) -> models.PointStruct:
    """Convert a SpikeDocument into a Qdrant PointStruct with deterministic UUID."""
    point_id = chunk_point_id(doc.chunk_id)
    return models.PointStruct(
        id=point_id,
        vector={
            DENSE_VECTOR_NAME: list(doc.dense_vector),
            SPARSE_VECTOR_NAME: models.SparseVector(
                indices=list(doc.sparse_indices),
                values=list(doc.sparse_values),
            ),
        },
        payload={
            "chunk_id": doc.chunk_id,
            "text": doc.text,
            "metadata": dict(doc.metadata),
        },
    )


def _query_rrf(
    client: QdrantClient,
    collection_name: str,
    query_dense: Sequence[float],
    query_sparse_indices: Sequence[int],
    query_sparse_values: Sequence[float],
    candidate_k: int,
    top_k: int,
) -> list[SpikeHit]:
    """Execute dense + sparse prefetch fused via Reciprocal Rank Fusion."""
    response = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=list(query_dense),
                using=DENSE_VECTOR_NAME,
                limit=candidate_k,
            ),
            models.Prefetch(
                query=models.SparseVector(
                    indices=list(query_sparse_indices),
                    values=list(query_sparse_values),
                ),
                using=SPARSE_VECTOR_NAME,
                limit=candidate_k,
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k,
        with_payload=True,
    )

    hits: list[SpikeHit] = []
    for point in response.points:
        payload = point.payload or {}
        hits.append(
            SpikeHit(
                chunk_id=str(payload["chunk_id"]),
                score=float(point.score),
                text=str(payload["text"]),
                metadata=dict(payload.get("metadata") or {}),
            )
        )
    return hits


def run_embedded_rrf_spike(
    documents: Sequence[SpikeDocument],
    query_dense: Sequence[float],
    query_sparse_indices: Sequence[int],
    query_sparse_values: Sequence[float],
    *,
    storage_path: Path | None = None,
    candidate_k: int = 10,
    top_k: int = 3,
    collection_name: str = DEFAULT_COLLECTION,
) -> list[SpikeHit]:
    """Upsert documents and run an embedded Qdrant RRF hybrid query.

    When ``storage_path`` is provided, the client is closed after upsert and
    reopened from disk before querying to verify local persistence.
    """
    dense_dim = _validate_inputs(
        documents=documents,
        query_dense=query_dense,
        query_sparse_indices=query_sparse_indices,
        query_sparse_values=query_sparse_values,
        candidate_k=candidate_k,
        top_k=top_k,
    )

    points = [_to_point(doc) for doc in documents]

    if storage_path is None:
        client = _create_client(None)
        try:
            _ensure_collection(client, collection_name, dense_dim)
            client.upsert(collection_name=collection_name, points=points)
            return _query_rrf(
                client=client,
                collection_name=collection_name,
                query_dense=query_dense,
                query_sparse_indices=query_sparse_indices,
                query_sparse_values=query_sparse_values,
                candidate_k=candidate_k,
                top_k=top_k,
            )
        finally:
            client.close()

    writer = _create_client(storage_path)
    try:
        _ensure_collection(writer, collection_name, dense_dim)
        writer.upsert(collection_name=collection_name, points=points)
    finally:
        writer.close()

    reader = _create_client(storage_path)
    try:
        return _query_rrf(
            client=reader,
            collection_name=collection_name,
            query_dense=query_dense,
            query_sparse_indices=query_sparse_indices,
            query_sparse_values=query_sparse_values,
            candidate_k=candidate_k,
            top_k=top_k,
        )
    finally:
        reader.close()
