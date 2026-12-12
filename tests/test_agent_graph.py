"""Deterministic tests for LangGraph agent workflow (FR-6, FR-7, FR-8, FR-17, FR-19, NFR-4)."""

from __future__ import annotations

import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rag_assistant.agent import (
    ChatMessage,
    ChatTurn,
    Citation,
    GradeResult,
    RagResponse,
    RewriteQueryResult,
    RouteDecision,
    StandaloneQueryResult,
    VerificationResult,
    run_agent,
)
from rag_assistant.config import AppSettings, load_settings
from rag_assistant.retrieve import MetadataFilter, RetrievedChunk


def _settings(tmp_path: Path, **agent_overrides: Any) -> AppSettings:
    return load_settings(
        profile="local",
        agent={
            "mode": "thorough",
            "max_retries": 2,
            "timeout_seconds": 180.0,
            **agent_overrides,
        },
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "agent_kb",
        },
    )


def _chunk(chunk_id: str, source: str, text: str, score: float = 0.9) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=chunk_id,
        text=text,
        score=score,
        source=source,
        doc_type="md",
        page=1,
    )


class _MappingRetriever:
    """Deterministic retriever returning scripted chunks keyed by query substring."""

    def __init__(self, mapping: dict[str, list[RetrievedChunk]]) -> None:
        self._mapping = mapping
        self.queries: list[str] = []

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        self.queries.append(query)
        for key, chunks in self._mapping.items():
            if key in query:
                return list(chunks)
        return []


class _SequenceChat:
    """Scripted ChatClient returning pre-arranged JSON outputs in call order."""

    def __init__(self, outputs: Sequence[str], *, delay_seconds: float = 0.0) -> None:
        self._outputs = list(outputs)
        self._delay_seconds = delay_seconds
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        if self._delay_seconds > 0:
            time.sleep(self._delay_seconds)
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._outputs) - 1)
        return self._outputs[idx]


def test_agent_direct_answer_and_out_of_scope_routes(tmp_path: Path) -> None:
    """Direct answer skips retrieval; out_of_scope declines without retrieval."""
    settings = _settings(tmp_path)
    retriever = _MappingRetriever({})

    direct_chat = _SequenceChat(
        [
            RouteDecision(route="direct_answer", reason="greeting").model_dump_json(),
            RagResponse(answer="Hello! How can I help?", citations=[]).model_dump_json(),
        ]
    )
    direct_res = run_agent("Hello!", settings, retriever=retriever, chat_client=direct_chat)
    assert direct_res.route == "direct_answer"
    assert direct_res.response.declined is False
    assert direct_res.response.answer == "Hello! How can I help?"
    assert retriever.queries == []
    assert [s.node for s in direct_res.trace] == ["contextualize", "route", "direct_answer"]

    oos_chat = _SequenceChat(
        [RouteDecision(route="out_of_scope", reason="live weather").model_dump_json()]
    )
    oos_res = run_agent("Weather in Pune?", settings, retriever=retriever, chat_client=oos_chat)
    assert oos_res.route == "out_of_scope"
    assert oos_res.response.declined is True
    assert oos_res.response.refusal_reason == "out_of_scope"
    assert retriever.queries == []


def test_agent_grade_rewrite_retry_and_verify_succeeds(tmp_path: Path) -> None:
    """Low-relevance initial chunks trigger rewrite_query, re-retrieval, and verification."""
    settings = _settings(tmp_path, max_retries=2)
    weak_chunk = _chunk("misc.md#c0000", "misc.md", "Unrelated hardware notes.", score=0.4)
    good_chunk = _chunk(
        "policy.md#c0000",
        "policy.md",
        "All data remains strictly local on port 11434.",
        score=0.92,
    )
    retriever = _MappingRetriever(
        {
            "privacy setup": [weak_chunk],
            "local ollama port": [good_chunk],
        }
    )

    chat = _SequenceChat(
        [
            # 1. route
            RouteDecision(
                route="single_retrieval",
                reason="needs docs",
                sub_queries=["privacy setup"],
            ).model_dump_json(),
            # 2. grade attempt 1 -> irrelevant
            GradeResult(
                relevant=False,
                relevant_chunk_ids=[],
                reason="chunk only discusses hardware",
            ).model_dump_json(),
            # 3. rewrite_query
            RewriteQueryResult(
                rewritten_queries=["local ollama port"],
                reason="target local runtime settings",
            ).model_dump_json(),
            # 4. grade attempt 2 -> relevant
            GradeResult(
                relevant=True,
                relevant_chunk_ids=["policy.md#c0000"],
                reason="contains exact local port policy",
            ).model_dump_json(),
            # 5. generate
            RagResponse(
                answer="All data stays local on port 11434.",
                citations=[
                    Citation(
                        document="policy.md",
                        page=1,
                        chunk_id="policy.md#c0000",
                        supporting_excerpt="All data remains strictly local on port 11434.",
                    )
                ],
            ).model_dump_json(),
            # 6. verify
            VerificationResult(
                supported=True,
                unsupported_claims=[],
                reason="all claims supported",
            ).model_dump_json(),
        ]
    )

    seen_nodes: list[str] = []
    result = run_agent(
        "What is the privacy setup?",
        settings,
        retriever=retriever,
        chat_client=chat,
        on_step=lambda step: seen_nodes.append(step.node),
    )

    assert result.response.declined is False
    assert result.retry_count == 1
    assert result.total_elapsed_ms >= 0.0
    assert seen_nodes == [s.node for s in result.trace]
    assert retriever.queries == ["privacy setup", "local ollama port"]
    assert result.response.citations[0].chunk_id == "policy.md#c0000"
    assert [s.node for s in result.trace] == [
        "contextualize",
        "route",
        "retrieve",
        "grade",
        "rewrite_query",
        "retrieve",
        "grade",
        "generate",
        "verify",
    ]
    assert result.trace[5].retrieved_chunk_ids == ["policy.md#c0000"]
    assert result.trace[5].scores == [0.92]


def test_agent_multi_hop_and_followup_rewriting(tmp_path: Path) -> None:
    """Multi-turn history rewrites query and multi_hop_retrieval merges deduplicated chunks."""
    settings = _settings(tmp_path)
    c1 = _chunk("a.md#c0000", "a.md", "Qdrant runs embedded.", score=0.88)
    c2 = _chunk("b.md#c0000", "b.md", "Ollama serves qwen3.5:4b.", score=0.91)
    retriever = _MappingRetriever({"qdrant": [c1], "ollama": [c1, c2]})

    chat = _SequenceChat(
        [
            StandaloneQueryResult(
                standalone_query="Compare qdrant and ollama roles"
            ).model_dump_json(),
            RouteDecision(
                route="multi_hop_retrieval",
                reason="two sub-topics",
                sub_queries=["qdrant role", "ollama role"],
            ).model_dump_json(),
            GradeResult(
                relevant=True,
                relevant_chunk_ids=["a.md#c0000", "b.md#c0000"],
                reason="both sub-topics covered",
            ).model_dump_json(),
            RagResponse(
                answer="Qdrant runs embedded and Ollama serves qwen3.5:4b.",
                citations=[
                    Citation(
                        document="a.md",
                        page=1,
                        chunk_id="a.md#c0000",
                        supporting_excerpt="Qdrant runs embedded.",
                    ),
                    Citation(
                        document="b.md",
                        page=1,
                        chunk_id="b.md#c0000",
                        supporting_excerpt="Ollama serves qwen3.5:4b.",
                    ),
                ],
            ).model_dump_json(),
            VerificationResult(supported=True, reason="verified").model_dump_json(),
        ]
    )

    history = [ChatTurn(role="user", content="Tell me about Qdrant and Ollama")]
    result = run_agent(
        "Compare their roles",
        settings,
        retriever=retriever,
        chat_client=chat,
        history=history,
    )

    assert result.route == "multi_hop_retrieval"
    assert result.response.declined is False
    assert len(result.response.citations) == 2
    assert retriever.queries == ["qdrant role", "ollama role"]


def test_agent_declines_below_threshold_or_when_verifier_rejects(tmp_path: Path) -> None:
    """Calibrated threshold refusal (FR-8) and claim verifier rejection (FR-7) decline safely."""
    threshold_settings = _settings(tmp_path, max_retries=0, evidence_score_threshold=0.75)
    low_retriever = _MappingRetriever({"SLA": [_chunk("sla.md#c0000", "sla.md", "SLA", score=0.4)]})
    chat_low = _SequenceChat(
        [
            RouteDecision(
                route="single_retrieval", reason="docs", sub_queries=["SLA"]
            ).model_dump_json()
        ]
    )

    res_low = run_agent(
        "What is the SLA?", threshold_settings, retriever=low_retriever, chat_client=chat_low
    )
    assert res_low.response.declined is True
    assert res_low.response.refusal_reason == "insufficient_evidence"

    # Now test FR-7 verifier rejecting an unsupported claim despite valid citation format.
    settings = _settings(tmp_path)
    retriever = _MappingRetriever(
        {"SLA": [_chunk("sla.md#c0000", "sla.md", "Uptime target is 99%.", score=0.95)]}
    )
    chat_unverified = _SequenceChat(
        [
            RouteDecision(
                route="single_retrieval", reason="docs", sub_queries=["SLA"]
            ).model_dump_json(),
            GradeResult(
                relevant=True, relevant_chunk_ids=["sla.md#c0000"], reason="relevant"
            ).model_dump_json(),
            RagResponse(
                answer="Uptime target is 99% and includes free 24/7 phone support.",
                citations=[
                    Citation(
                        document="sla.md",
                        page=1,
                        chunk_id="sla.md#c0000",
                        supporting_excerpt="Uptime target is 99%.",
                    )
                ],
            ).model_dump_json(),
            VerificationResult(
                supported=False,
                unsupported_claims=["includes free 24/7 phone support"],
                reason="phone support not mentioned",
            ).model_dump_json(),
        ]
    )

    res_unverified = run_agent(
        "What is the SLA?", settings, retriever=retriever, chat_client=chat_unverified
    )
    assert res_unverified.response.declined is True
    assert "claim_verification_failed" in (res_unverified.response.refusal_reason or "")


def test_agent_enforces_step_token_and_timeout_budgets(tmp_path: Path) -> None:
    """Per-query max_steps, token_budget, and timeout_seconds degrade gracefully (FR-19)."""
    chunk = _chunk("doc.md#c0000", "doc.md", "Local RAG facts.", score=0.9)
    retriever = _MappingRetriever({"facts": [chunk]})

    # 1. max_steps limit
    step_settings = _settings(tmp_path, max_steps=3)
    step_chat = _SequenceChat(
        [
            RouteDecision(
                route="single_retrieval", reason="docs", sub_queries=["facts"]
            ).model_dump_json(),
        ]
    )
    step_res = run_agent("facts?", step_settings, retriever=retriever, chat_client=step_chat)
    assert step_res.response.declined is True
    assert step_res.response.refusal_reason == "budget_exceeded: max_steps_exceeded"

    # 2. token_budget limit
    token_settings = _settings(tmp_path, token_budget=128)
    huge_payload = RouteDecision(
        route="single_retrieval",
        reason="x" * 600,
        sub_queries=["facts"],
    ).model_dump_json()
    token_res = run_agent(
        "facts?",
        token_settings,
        retriever=retriever,
        chat_client=_SequenceChat([huge_payload]),
    )
    assert token_res.response.declined is True
    assert token_res.response.refusal_reason == "budget_exceeded: token_budget_exceeded"

    # 3. timeout_seconds limit
    timeout_settings = _settings(tmp_path, timeout_seconds=0.05)
    slow_chat = _SequenceChat(
        [
            RouteDecision(
                route="single_retrieval", reason="docs", sub_queries=["facts"]
            ).model_dump_json()
        ],
        delay_seconds=0.08,
    )
    timeout_res = run_agent("facts?", timeout_settings, retriever=retriever, chat_client=slow_chat)
    assert timeout_res.response.declined is True
    assert timeout_res.response.refusal_reason == "budget_exceeded: timeout_exceeded"
