"""Optional deterministic reranking for retrieved chunks (FR-4 / Phase 3)."""

from __future__ import annotations

import re
from collections.abc import Sequence
from typing import Protocol

from rag_assistant.config.settings import RerankerKind
from rag_assistant.retrieve.models import RetrievedChunk

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


class ChunkReranker(Protocol):
    """Protocol for second-stage rerankers."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Re-score and return up to ``top_k`` chunks ordered by descending relevance."""
        ...


def _tokenize(text: str) -> set[str]:
    return set(_TOKEN_RE.findall(text.lower()))


class LexicalOverlapReranker:
    """Deterministic zero-dependency reranker combining retrieval rank score and lexical match."""

    def rerank(
        self,
        query: str,
        chunks: Sequence[RetrievedChunk],
        *,
        top_k: int,
    ) -> list[RetrievedChunk]:
        """Blend normalized base score (0.6), token coverage (0.3), and phrase match (0.1)."""
        if top_k < 1:
            raise ValueError("top_k must be >= 1")
        if not chunks:
            return []

        max_base = max(chunk.score for chunk in chunks)
        query_tokens = _tokenize(query)
        normalized_query = " ".join(query.lower().split())

        scored: list[tuple[float, int, RetrievedChunk]] = []
        for idx, chunk in enumerate(chunks):
            norm_base = (chunk.score / max_base) if max_base > 0.0 else 0.0
            if query_tokens:
                chunk_tokens = _tokenize(chunk.text)
                overlap_ratio = len(query_tokens & chunk_tokens) / len(query_tokens)
            else:
                overlap_ratio = 0.0
            phrase_bonus = (
                1.0
                if normalized_query and normalized_query in " ".join(chunk.text.lower().split())
                else 0.0
            )
            combined = 0.6 * norm_base + 0.3 * overlap_ratio + 0.1 * phrase_bonus
            scored.append((combined, idx, chunk))

        scored.sort(key=lambda item: (-item[0], item[1]))
        return [
            chunk.model_copy(update={"score": round(score, 6)})
            for score, _, chunk in scored[:top_k]
        ]


def build_reranker(kind: RerankerKind) -> ChunkReranker | None:
    """Construct an optional reranker from configuration."""
    if kind == "none":
        return None
    if kind == "lexical":
        return LexicalOverlapReranker()
    raise ValueError(f"Unsupported reranker kind: {kind}")
