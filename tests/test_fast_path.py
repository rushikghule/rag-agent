"""Deterministic tests for the low-latency fast agent mode and checkpoint allow-list."""

from __future__ import annotations

import logging
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer

from rag_assistant.agent import ChatMessage, run_agent
from rag_assistant.agent.checkpointing import ALLOWED_MSGPACK_MODULES
from rag_assistant.agent.fast_path import (
    build_compact_response,
    fast_grade,
    fast_route,
    lexical_support,
    needs_followup_rewrite,
)
from rag_assistant.config import AppSettings, load_settings
from rag_assistant.retrieve import RetrievedChunk


def _chunk(chunk_id: str, text: str, score: float = 0.03, page: int | None = 1) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id, text=text, score=score, source="doc.pdf", doc_type="pdf", page=page
    )


def _settings(tmp_path: Path, **agent: Any) -> AppSettings:
    return load_settings(
        profile="local",
        agent={"mode": "fast", **agent},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "fast_kb",
        },
    )


class _CountingChat:
    def __init__(self, reply: str) -> None:
        self.reply = reply
        self.calls = 0

    def chat(self, messages: Sequence[ChatMessage], *, json_schema: Any = None) -> str:
        self.calls += 1
        return self.reply


class _StaticRetriever:
    def __init__(self, chunks: list[RetrievedChunk]) -> None:
        self._chunks = chunks

    def retrieve(self, query: str, *, top_k: int | None = None, filters: Any = None) -> list:
        return list(self._chunks)


def test_fast_route_and_followup_rules() -> None:
    assert fast_route("Hello!").route == "direct_answer"
    assert fast_route("hello, what is revenue?").route == "single_retrieval"
    assert fast_route("Compare VAE and GAN").route == "single_retrieval"
    assert needs_followup_rewrite("what about it?")
    assert needs_followup_rewrite("and 2023?")
    assert not needs_followup_rewrite("What was total revenue for fiscal 2023 in the filing?")


def test_fast_grade_keeps_top_relative_chunks() -> None:
    chunks = [_chunk("a", "x", 0.030), _chunk("b", "x", 0.028), _chunk("c", "x", 0.010)]
    selected = fast_grade(chunks, 0.0, max_chunks=3, relative_score=0.6)
    assert [c.chunk_id for c in selected] == ["a", "b"]
    assert fast_grade([], 0.0) == []


def test_lexical_support_requires_numbers_in_context() -> None:
    ctx = [_chunk("a", "Total revenue was $1,234.5 million in fiscal 2023 driven by services.")]
    ok, _ = lexical_support("Total revenue was 1,234.5 million in fiscal 2023.", ctx)
    assert ok
    bad, why = lexical_support("Total revenue was 9,999 million in fiscal 2023.", ctx)
    assert not bad and why.startswith("numbers_not_in_cited_context")


def test_build_compact_response_builds_valid_citations() -> None:
    chunks = [
        _chunk("doc.pdf#c0", "Cats are mammals. They purr."),
        _chunk("doc.pdf#c1", "A VAE learns a latent distribution. It samples with a decoder."),
    ]
    resp = build_compact_response("A VAE learns a latent distribution [2].", chunks)
    assert not resp.declined
    assert resp.answer == "A VAE learns a latent distribution."
    assert [c.chunk_id for c in resp.citations] == ["doc.pdf#c1"]
    assert "latent distribution" in resp.citations[0].supporting_excerpt


def test_build_compact_response_refusal_and_missing_markers() -> None:
    chunks = [_chunk("doc.pdf#c0", "A VAE learns a latent distribution.")]
    refusal = build_compact_response("INSUFFICIENT_EVIDENCE", chunks)
    assert refusal.declined and refusal.refusal_reason == "no_supporting_evidence"
    fallback = build_compact_response("A VAE learns a latent distribution.", chunks)
    assert not fallback.declined and fallback.citations[0].chunk_id == "doc.pdf#c0"


def test_fast_mode_uses_single_llm_call(tmp_path: Path) -> None:
    chunks = [_chunk("doc.pdf#c0", "A VAE learns a latent distribution over data.")]
    chat = _CountingChat("A VAE learns a latent distribution over data [1].")
    result = run_agent(
        "What is a VAE?", _settings(tmp_path), retriever=_StaticRetriever(chunks), chat_client=chat
    )
    assert chat.calls == 1
    assert result.response.declined is False
    assert result.response.citations[0].chunk_id == "doc.pdf#c0"
    decisions = {step.node: step.decision for step in result.trace}
    assert decisions["route"].startswith("single_retrieval")
    assert decisions["grade"].startswith("fast_grade")
    assert decisions["verify"].startswith("verified_supported")


def test_fast_mode_rejects_unsupported_number(tmp_path: Path) -> None:
    chunks = [_chunk("doc.pdf#c0", "Revenue grew steadily during the fiscal year.")]
    chat = _CountingChat("Revenue grew steadily by 42 percent during the fiscal year [1].")
    result = run_agent(
        "How much did revenue grow?",
        _settings(tmp_path),
        retriever=_StaticRetriever(chunks),
        chat_client=chat,
    )
    assert chat.calls == 1
    assert result.response.declined is True
    assert "claim_verification_failed" in (result.response.refusal_reason or "")


def test_checkpoint_allow_list_avoids_msgpack_warning(caplog: Any) -> None:
    serde = JsonPlusSerializer(allowed_msgpack_modules=list(ALLOWED_MSGPACK_MODULES))
    chunk = _chunk("doc.pdf#c0", "text")
    with caplog.at_level(logging.WARNING):
        kind, blob = serde.dumps_typed({"chunks": [chunk]})
        restored = serde.loads_typed((kind, blob))
    assert restored["chunks"][0] == chunk
    assert not any("unregistered type" in rec.getMessage() for rec in caplog.records)
