"""Local Ollama embedding client and compatibility validation (FR-3)."""

from __future__ import annotations

from collections.abc import Sequence

import httpx

from rag_assistant.config import AppSettings, IndexCompatibilityError


class EmbeddingError(RuntimeError):
    """Raised when the local embedding runtime fails or returns malformed output."""


def validate_embedder_settings(
    *,
    model_name: str,
    dimension: int,
    settings: AppSettings,
) -> None:
    """Refuse an embedder whose model name or dimension conflicts with active settings."""
    if model_name != settings.ollama.embedding_model:
        raise IndexCompatibilityError(
            f"Embedder model '{model_name}' does not match configured "
            f"'{settings.ollama.embedding_model}'."
        )
    if dimension != settings.ollama.embedding_dimension:
        raise IndexCompatibilityError(
            f"Embedder dimension {dimension} does not match configured "
            f"{settings.ollama.embedding_dimension}."
        )


class OllamaEmbedder:
    """Batch embedding client calling local Ollama's `/api/embed` endpoint."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
        batch_size: int = 32,
        timeout: float = 30.0,
    ) -> None:
        if batch_size < 1:
            raise ValueError("batch_size must be >= 1")
        if timeout <= 0:
            raise ValueError("timeout must be > 0")

        self._base_url = settings.ollama.base_url.rstrip("/")
        self._model_name = settings.ollama.embedding_model
        self._dimension = settings.ollama.embedding_dimension
        self._http_client = http_client
        self._batch_size = batch_size
        self._timeout = timeout

    @property
    def model_name(self) -> str:
        """Configured Ollama embedding model tag."""
        return self._model_name

    @property
    def dimension(self) -> int:
        """Configured embedding vector dimension."""
        return self._dimension

    def _embed_batch(self, client: httpx.Client, batch: Sequence[str]) -> list[list[float]]:
        url = f"{self._base_url}/api/embed"
        try:
            response = client.post(
                url,
                json={"model": self._model_name, "input": list(batch), "truncate": True},
                timeout=self._timeout,
            )
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise EmbeddingError(
                f"Ollama embedding request failed for model '{self._model_name}': {exc}"
            ) from exc

        raw_embeddings = payload.get("embeddings") if isinstance(payload, dict) else None
        if not isinstance(raw_embeddings, list):
            raise EmbeddingError("Ollama /api/embed response missing 'embeddings' list")
        if len(raw_embeddings) != len(batch):
            raise EmbeddingError(
                f"Ollama returned {len(raw_embeddings)} embeddings for batch of {len(batch)}"
            )

        vectors: list[list[float]] = []
        for idx, raw_vec in enumerate(raw_embeddings):
            if not isinstance(raw_vec, list):
                raise EmbeddingError(f"Embedding entry {idx} is not a list")
            vec = [float(val) for val in raw_vec]
            if len(vec) != self._dimension:
                raise IndexCompatibilityError(
                    f"Model '{self._model_name}' produced dimension {len(vec)}, "
                    f"expected {self._dimension}. Refusing to mix embedding spaces."
                )
            vectors.append(vec)
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a sequence of document texts in deterministic batches."""
        if not texts:
            return []

        results: list[list[float]] = []
        if self._http_client is not None:
            for start in range(0, len(texts), self._batch_size):
                results.extend(
                    self._embed_batch(self._http_client, texts[start : start + self._batch_size])
                )
            return results

        with httpx.Client(timeout=self._timeout) as client:
            for start in range(0, len(texts), self._batch_size):
                results.extend(self._embed_batch(client, texts[start : start + self._batch_size]))
        return results

    def embed_query(self, text: str) -> list[float]:
        """Embed a single non-empty search query."""
        if not text.strip():
            raise ValueError("Query text must not be empty")
        return self.embed_documents([text])[0]
