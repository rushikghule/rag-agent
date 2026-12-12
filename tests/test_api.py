"""Deterministic tests for FastAPI backend, SSE streaming, and corpus management (FR-10 / FR-22)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
from fastapi.testclient import TestClient

from rag_assistant.agent import (
    ChatMessage,
    Citation,
    GradeResult,
    RagResponse,
    RouteDecision,
    StandaloneQueryResult,
    VerificationResult,
)
from rag_assistant.api import create_app
from rag_assistant.config import AppSettings, load_settings


class _FakeEmbedder:
    model_name = "qwen3-embedding:0.6b"
    dimension = 4

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    def embed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _ScriptedApiChat:
    def __init__(self, outputs: Sequence[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._outputs) - 1)
        return self._outputs[idx]


def _settings(tmp_path: Path) -> AppSettings:
    return load_settings(
        profile="local",
        ollama={"embedding_dimension": 4},
        agent={"mode": "thorough", "max_retries": 2, "timeout_seconds": 180.0},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "api_kb",
        },
    )


def _mock_tags(*, status_code: int = 200) -> httpx.Client:
    def handler(_req: httpx.Request) -> httpx.Response:
        if status_code != 200:
            return httpx.Response(status_code, json={"error": "down"})
        return httpx.Response(
            200,
            json={"models": [{"name": "qwen3.5:4b"}, {"name": "qwen3-embedding:0.6b"}]},
        )

    return httpx.Client(transport=httpx.MockTransport(handler))


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        ev_type = ""
        ev_data = ""
        for line in block.splitlines():
            if line.startswith("event:"):
                ev_type = line.slice(6).strip() if hasattr(line, "slice") else line[6:].strip()
            elif line.startswith("data:"):
                ev_data += line[5:].strip()
        if ev_type and ev_data:
            events.append((ev_type, json.loads(ev_data)))
    return events


def test_ui_offline_and_health_endpoints(tmp_path: Path) -> None:
    """UI HTML contains no external CDN URLs; /health reflects Ollama/Qdrant status."""
    settings = _settings(tmp_path)
    healthy_app = create_app(settings, embedder=_FakeEmbedder(), http_client=_mock_tags())
    with TestClient(healthy_app) as client:
        html_res = client.get("/")
        assert html_res.status_code == 200
        assert "Local Agentic RAG Knowledge Assistant" in html_res.text
        assert "https://" not in html_res.text
        assert "http://" not in html_res.text

        health_res = client.get("/health")
        assert health_res.status_code == 200
        assert health_res.json()["status"] == "healthy"
        assert client.get("/favicon.ico").status_code == 204

    unhealthy_app = create_app(
        settings,
        embedder=_FakeEmbedder(),
        http_client=_mock_tags(status_code=503),
    )
    with TestClient(unhealthy_app) as client:
        assert client.get("/health").status_code == 503


def test_corpus_upload_status_hitl_delete_and_reindex(tmp_path: Path) -> None:
    """Corpus upload, status tracking, chunk lookup, and HITL delete/reindex work end-to-end."""
    settings = _settings(tmp_path)
    app = create_app(settings, embedder=_FakeEmbedder(), http_client=_mock_tags())

    with TestClient(app) as client:
        # Reject unsupported extension and path traversal.
        bad_ext = client.post(
            "/api/corpus/upload",
            files={"file": ("image.png", b"png", "image/png")},
        )
        assert bad_ext.status_code == 400

        bad_path = client.post(
            "/api/corpus/upload",
            files={"file": ("../escape.md", b"# bad", "text/markdown")},
        )
        assert bad_path.status_code == 400

        # Upload valid markdown document with tags and date.
        upload_res = client.post(
            "/api/corpus/upload",
            files={"file": ("policy.md", b"# Security\nData stays local.", "text/markdown")},
            data={"tags": "security, policy", "doc_date": "2026-12-01"},
        )
        assert upload_res.status_code == 201
        assert upload_res.json()["ingested_files"] == ["policy.md"]

        corpus_res = client.get("/api/corpus")
        assert corpus_res.status_code == 200
        corpus_data = corpus_res.json()
        assert corpus_data["document_count"] == 1
        assert corpus_data["documents"][0]["status"] == "indexed"
        assert corpus_data["documents"][0]["tags"] == ["security", "policy"]

        # Modify file on disk without syncing -> status reports stale.
        (settings.storage.corpus_dir / "policy.md").write_text(
            "# Security\nUpdated local rule.",
            encoding="utf-8",
        )
        stale_data = client.get("/api/corpus").json()
        assert stale_data["documents"][0]["status"] == "stale"

        # Chunk lookup endpoint for clickable citations.
        chunk_res = client.get("/api/corpus/chunks/policy.md%23c0000")
        assert chunk_res.status_code == 200
        assert "Data stays local." in chunk_res.json()["text"]

        # Delete requires explicit HITL approval via interrupt().
        del_req = client.delete("/api/corpus/policy.md")
        assert del_req.status_code == 202
        del_payload = del_req.json()
        assert del_payload["status"] == "pending_approval"
        assert (settings.storage.corpus_dir / "policy.md").is_file()

        # Rejecting leaves file and index untouched.
        reject_res = client.post(
            f"/api/approvals/{del_payload['thread_id']}",
            json={"approved": False, "reason": "keep file"},
        )
        assert reject_res.status_code == 200
        assert reject_res.json()["status"] == "rejected"
        assert (settings.storage.corpus_dir / "policy.md").is_file()

        # Approving deletes file, sidecar, and Qdrant vectors.
        del_req2 = client.delete("/api/corpus/policy.md").json()
        approve_res = client.post(
            f"/api/approvals/{del_req2['thread_id']}",
            json={"approved": True},
        )
        assert approve_res.status_code == 200
        assert approve_res.json()["status"] == "executed"
        assert not (settings.storage.corpus_dir / "policy.md").exists()
        assert client.get("/api/corpus").json()["total_chunks_indexed"] == 0

        # Reindex also pauses via interrupt() and executes on approval.
        reindex_req = client.post("/api/reindex")
        assert reindex_req.status_code == 202
        reindex_tid = reindex_req.json()["thread_id"]
        reindex_done = client.post(f"/api/approvals/{reindex_tid}", json={"approved": True})
        assert reindex_done.status_code == 200
        assert reindex_done.json()["status"] == "executed"


def test_chat_and_sse_streaming_with_clickable_citations(tmp_path: Path) -> None:
    """/api/chat persists multi-turn history and /api/chat/stream emits SSE citation events."""
    settings = _settings(tmp_path)
    chat = _ScriptedApiChat(
        [
            # Turn 1 (/api/chat)
            RouteDecision(
                route="single_retrieval",
                reason="docs",
                sub_queries=["Where does data stay?"],
            ).model_dump_json(),
            GradeResult(
                relevant=True,
                relevant_chunk_ids=["policy.md#c0000"],
                reason="relevant",
            ).model_dump_json(),
            RagResponse(
                answer="All data stays local on your machine.",
                citations=[
                    Citation(
                        document="policy.md",
                        chunk_id="policy.md#c0000",
                        supporting_excerpt="All data stays local on your machine.",
                    )
                ],
            ).model_dump_json(),
            VerificationResult(supported=True, reason="ok").model_dump_json(),
            # Turn 2 (/api/chat/stream) on same thread_id -> starts with follow-up rewrite
            StandaloneQueryResult(
                standalone_query="What port does Ollama use locally?"
            ).model_dump_json(),
            RouteDecision(
                route="single_retrieval",
                reason="docs",
                sub_queries=["What port does Ollama use locally?"],
            ).model_dump_json(),
            GradeResult(
                relevant=True,
                relevant_chunk_ids=["policy.md#c0000"],
                reason="relevant",
            ).model_dump_json(),
            RagResponse(
                answer="Ollama runs locally on port 11434.",
                citations=[
                    Citation(
                        document="policy.md",
                        chunk_id="policy.md#c0000",
                        supporting_excerpt="Ollama runs on port 11434.",
                    )
                ],
            ).model_dump_json(),
            VerificationResult(supported=True, reason="ok").model_dump_json(),
        ]
    )

    app = create_app(
        settings,
        embedder=_FakeEmbedder(),
        chat_client=chat,
        http_client=_mock_tags(),
    )

    with TestClient(app) as client:
        client.post(
            "/api/corpus/upload",
            files={
                "file": (
                    "policy.md",
                    b"# Policy\nAll data stays local on your machine. Ollama runs on port 11434.",
                    "text/markdown",
                )
            },
        )

        # Turn 1: non-streaming JSON chat.
        res1 = client.post(
            "/api/chat",
            json={
                "question": "Where does data stay?",
                "thread_id": "web-session-1",
                "include_trace": True,
            },
        )
        assert res1.status_code == 200
        body1 = res1.json()
        assert body1["thread_id"] == "web-session-1"
        assert body1["response"]["declined"] is False
        assert len(body1["trace"]) >= 4

        # Turn 2: SSE streaming chat on same thread_id.
        stream_res = client.post(
            "/api/chat/stream",
            json={
                "question": "And what port does it use?",
                "thread_id": "web-session-1",
            },
        )
        assert stream_res.status_code == 200
        events = _parse_sse(stream_res.text)
        event_names = [name for name, _ in events]
        assert "status" in event_names
        assert "step" in event_names
        assert "token" in event_names
        assert "citation" in event_names
        assert event_names[-1] == "done"

        step_nodes = [data["node"] for name, data in events if name == "step"]
        assert "route" in step_nodes
        assert "verify" in step_nodes
        done_payload = events[-1][1]
        assert done_payload["total_elapsed_ms"] >= 0.0

        citation_ev = next(data for name, data in events if name == "citation")
        assert citation_ev["chunk_id"] == "policy.md#c0000"
        assert citation_ev["chunk_url"] == "/api/corpus/chunks/policy.md%23c0000"

        # Clicking the citation URL returns the full chunk from Qdrant.
        clicked = client.get(citation_ev["chunk_url"])
        assert clicked.status_code == 200
        assert clicked.json()["chunk_id"] == "policy.md#c0000"

        # Rate the answer and promote it to the golden set (FR-26).
        rate_res = client.post(
            "/api/ratings",
            json={
                "thread_id": "web-session-1",
                "question": "And what port does it use?",
                "answer": "Ollama runs locally on port 11434.",
                "rating": "up",
                "comment": "Accurate port citation.",
                "cited_sources": ["policy.md"],
                "cited_chunk_ids": ["policy.md#c0000"],
            },
        )
        assert rate_res.status_code == 201
        rating_id = rate_res.json()["rating_id"]
        assert len(client.get("/api/ratings").json()) == 1

        promote_res = client.post(f"/api/ratings/{rating_id}/promote", json={})
        assert promote_res.status_code == 200
        assert promote_res.json()["id"] == f"rated-{rating_id}"
        assert (settings.storage.qdrant_path / "promoted_golden_set.json").is_file()


def test_sse_stream_emits_error_event_on_runtime_failure(tmp_path: Path) -> None:
    """SSE /api/chat/stream emits an `error` event instead of crashing ASGI on LLM faults."""
    from rag_assistant.agent import ChatGenerationError

    class _FailingChat:
        def chat(self, messages: Sequence[ChatMessage], *, json_schema: Any = None) -> str:
            raise ChatGenerationError("Ollama chat request failed: timed out")

    settings = _settings(tmp_path)
    app = create_app(
        settings,
        embedder=_FakeEmbedder(),
        chat_client=_FailingChat(),
        http_client=_mock_tags(),
    )
    with TestClient(app) as client:
        res = client.post("/api/chat/stream", json={"question": "Hello?"})
        assert res.status_code == 200
        events = _parse_sse(res.text)
        assert [name for name, _ in events] == ["status", "step", "error"]
        assert "timed out" in events[-1][1]["error"]
