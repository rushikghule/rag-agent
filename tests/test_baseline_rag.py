"""Deterministic tests for OllamaChatClient and baseline RAG answering (FR-4 / FR-18)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import httpx
import pytest

from rag_assistant.agent import (
    ChatGenerationError,
    ChatMessage,
    OllamaChatClient,
    RagResponse,
    answer_question,
)
from rag_assistant.config import AppSettings, load_settings
from rag_assistant.retrieve import RetrievedChunk


def _settings(tmp_path: Path) -> AppSettings:
    return load_settings(
        profile="local",
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "rag_kb",
        },
    )


class _StubRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
    ) -> list[RetrievedChunk]:
        return list(self._chunks)


class _ScriptedChatClient:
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
        return self._outputs[len(self.calls) - 1]


def test_ollama_chat_client_sends_deterministic_options_and_handles_errors(
    tmp_path: Path,
) -> None:
    """OllamaChatClient posts temperature/seed/format and raises ChatGenerationError on faults."""
    settings = _settings(tmp_path)
    seen_bodies: list[dict[str, Any]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(200, json={"message": {"content": '{"ok": true}'}})

    client = OllamaChatClient(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(ok_handler)),
    )
    output = client.chat(
        [ChatMessage(role="user", content="Hi")],
        json_schema={"type": "object"},
    )
    assert output == '{"ok": true}'
    assert seen_bodies[0]["model"] == "qwen3.5:4b"
    assert seen_bodies[0]["think"] is False
    assert seen_bodies[0]["options"] == {
        "temperature": 0.0,
        "seed": 42,
        "num_predict": 200,
        "num_ctx": 3072,
    }
    assert seen_bodies[0]["format"] == {"type": "object"}

    err_client = OllamaChatClient(
        settings,
        http_client=httpx.Client(transport=httpx.MockTransport(lambda _r: httpx.Response(500))),
    )
    with pytest.raises(ChatGenerationError, match="chat request failed"):
        err_client.chat([ChatMessage(role="user", content="Hi")])


def test_answer_question_declines_when_no_chunks_retrieved(tmp_path: Path) -> None:
    """Empty retrieval produces an immediate grounded refusal without calling LLM."""
    settings = _settings(tmp_path)
    chat_client = _ScriptedChatClient([])

    resp = answer_question(
        "What is the SLA?",
        settings,
        retriever=_StubRetriever([]),
        chat_client=chat_client,
    )

    assert resp.declined is True
    assert resp.refusal_reason == "no_supporting_evidence"
    assert resp.citations == []
    assert chat_client.calls == []


def test_answer_question_returns_verified_citations_and_repairs_once(tmp_path: Path) -> None:
    """Invalid first citation triggers one repair attempt; valid retry succeeds."""
    settings = _settings(tmp_path)
    chunk = RetrievedChunk(
        chunk_id="sla.md#c0000",
        text="The local assistant responds within 5 seconds on laptop hardware.",
        score=0.95,
        source="sla.md",
        doc_type="md",
        page=None,
        section="Performance",
    )

    bad_first = RagResponse(
        answer="It responds within 5 seconds.",
        citations=[
            {
                "document": "sla.md",
                "chunk_id": "sla.md#c0000",
                "supporting_excerpt": "Hallucinated excerpt not in text.",
            }
        ],
    ).model_dump_json()

    valid_second = RagResponse(
        answer="The local assistant responds within 5 seconds.",
        citations=[
            {
                "document": "sla.md",
                "chunk_id": "sla.md#c0000",
                "supporting_excerpt": "responds within 5 seconds on laptop hardware.",
            }
        ],
    ).model_dump_json()

    chat_client = _ScriptedChatClient([bad_first, valid_second])
    resp = answer_question(
        "How fast does it respond?",
        settings,
        retriever=_StubRetriever([chunk]),
        chat_client=chat_client,
    )

    assert resp.declined is False
    assert len(resp.citations) == 1
    assert len(chat_client.calls) == 2
    assert "<untrusted_context" in chat_client.calls[0][1].content


def test_answer_question_refuses_when_citations_remain_unverified(tmp_path: Path) -> None:
    """Persistent hallucinated citations force a safe refusal response."""
    settings = _settings(tmp_path)
    chunk = RetrievedChunk(
        chunk_id="doc.txt#c0000",
        text="Only local models are permitted.",
        score=0.8,
        source="doc.txt",
        doc_type="txt",
    )
    bad = RagResponse(
        answer="Cloud models are allowed.",
        citations=[
            {
                "document": "doc.txt",
                "chunk_id": "doc.txt#c0000",
                "supporting_excerpt": "Cloud models are allowed.",
            }
        ],
    ).model_dump_json()

    chat_client = _ScriptedChatClient([bad, bad])
    resp = answer_question(
        "Are cloud models allowed?",
        settings,
        retriever=_StubRetriever([chunk]),
        chat_client=chat_client,
    )

    assert resp.declined is True
    assert resp.citations == []
    assert (resp.refusal_reason or "").startswith("citation_validation_failed:")
