"""Deterministic unit tests for local Ollama embeddings and compatibility checks (FR-3)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rag_assistant.config import AppSettings, IndexCompatibilityError, load_settings
from rag_assistant.ingest import EmbeddingError, OllamaEmbedder, sync_corpus


def _settings(tmp_path: Path, *, dim: int = 4) -> AppSettings:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": dim},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "embed_kb",
        },
    )


def test_ollama_embedder_batches_and_preserves_order(tmp_path: Path) -> None:
    """embed_documents splits inputs into batches and preserves exact ordering."""
    settings = _settings(tmp_path, dim=3)
    seen_batches: list[list[str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.path == "/api/embed"
        body = json.loads(request.content.decode("utf-8"))
        assert body["model"] == "qwen3-embedding:0.6b"
        batch = body["input"]
        seen_batches.append(batch)
        embeddings = [[float(len(t)), float(i), 1.0] for i, t in enumerate(batch)]
        return httpx.Response(200, json={"embeddings": embeddings})

    client = httpx.Client(transport=httpx.MockTransport(handler))
    embedder = OllamaEmbedder(settings, http_client=client, batch_size=2)

    assert embedder.embed_documents([]) == []
    assert seen_batches == []

    vectors = embedder.embed_documents(["a", "bb", "ccc", "dddd", "eeeee"])
    assert seen_batches == [["a", "bb"], ["ccc", "dddd"], ["eeeee"]]
    assert vectors == [
        [1.0, 0.0, 1.0],
        [2.0, 1.0, 1.0],
        [3.0, 0.0, 1.0],
        [4.0, 1.0, 1.0],
        [5.0, 0.0, 1.0],
    ]
    assert embedder.embed_query("query") == [5.0, 0.0, 1.0]


def test_ollama_embedder_rejects_empty_query_and_dimension_mismatch(tmp_path: Path) -> None:
    """Empty query raises ValueError; wrong vector length raises IndexCompatibilityError."""
    settings = _settings(tmp_path, dim=4)

    def wrong_dim_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"embeddings": [[0.1, 0.2]]})

    embedder = OllamaEmbedder(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(wrong_dim_handler)),
    )

    with pytest.raises(ValueError, match="must not be empty"):
        embedder.embed_query("   ")

    with pytest.raises(IndexCompatibilityError, match="Refusing to mix embedding spaces"):
        embedder.embed_documents(["hello"])


def test_ollama_embedder_raises_embedding_error_on_http_or_payload_faults(tmp_path: Path) -> None:
    """HTTP failures, missing embeddings field, or count mismatch raise EmbeddingError."""
    settings = _settings(tmp_path, dim=2)

    err_client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(500, json={"error": "boom"}))
    )
    with pytest.raises(EmbeddingError, match="embedding request failed"):
        OllamaEmbedder(settings, http_client=err_client).embed_documents(["x"])

    bad_payload_client = httpx.Client(
        transport=httpx.MockTransport(lambda _r: httpx.Response(200, json={"embeddings": []}))
    )
    with pytest.raises(EmbeddingError, match="returned 0 embeddings"):
        OllamaEmbedder(settings, http_client=bad_payload_client).embed_documents(["x"])


def test_sync_corpus_with_ollama_embedder_mock_transport(tmp_path: Path) -> None:
    """End-to-end ingestion using OllamaEmbedder writes to Qdrant and skips on rerun."""
    settings = _settings(tmp_path, dim=4)
    settings.storage.corpus_dir.mkdir(parents=True)
    (settings.storage.corpus_dir / "policy.md").write_text(
        "# Rules\nAll processing remains local.",
        encoding="utf-8",
    )

    call_count = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_count
        call_count += 1
        batch = json.loads(request.content.decode("utf-8"))["input"]
        return httpx.Response(200, json={"embeddings": [[0.5, 0.5, 0.5, 0.5] for _ in batch]})

    embedder = OllamaEmbedder(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(handler)),
    )

    report1 = sync_corpus(settings, embedder=embedder)
    assert report1.ingested_files == ["policy.md"]
    assert report1.total_chunks_indexed == 1
    assert call_count == 1

    report2 = sync_corpus(settings, embedder=embedder)
    assert report2.unchanged_files == ["policy.md"]
    assert call_count == 1
