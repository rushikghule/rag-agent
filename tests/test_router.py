"""Deterministic unit tests for FR-5 query classification, FR-17 rewriting, and LangGraph."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import langgraph
import pytest

from rag_assistant.agent import (
    ChatMessage,
    ChatTurn,
    RouteDecision,
    StandaloneQueryResult,
    classify_query,
    rewrite_followup_query,
)


class _ScriptedRouterChat:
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


def test_langgraph_package_installed() -> None:
    """LangGraph 1.x orchestration dependency is installed and importable."""
    assert langgraph is not None


def test_rewrite_followup_query_single_turn_vs_multi_turn() -> None:
    """Single-turn queries skip LLM; multi-turn follow-ups resolve pronouns standalone."""
    chat = _ScriptedRouterChat(
        [
            StandaloneQueryResult(
                standalone_query="What is the chunk overlap for Qdrant indexing?"
            ).model_dump_json()
        ]
    )

    direct = rewrite_followup_query("  What is chunk size?  ", [], chat)
    assert direct == "What is chunk size?"
    assert chat.calls == []

    history = [
        ChatTurn(role="user", content="How does Qdrant indexing work?"),
        ChatTurn(role="assistant", content="It stores dense and sparse chunks."),
    ]
    rewritten = rewrite_followup_query("What is its chunk overlap?", history, chat)
    assert rewritten == "What is the chunk overlap for Qdrant indexing?"
    assert len(chat.calls) == 1
    assert "Qdrant indexing" in chat.calls[0][1].content

    with pytest.raises(ValueError, match="empty"):
        rewrite_followup_query("   ", history, chat)


@pytest.mark.parametrize(
    ("route", "sub_queries"),
    [
        ("direct_answer", []),
        ("single_retrieval", ["What is FR-23?"]),
        ("multi_hop_retrieval", ["What is FR-1?", "How does FR-13 use FR-1?"]),
        ("out_of_scope", []),
    ],
)
def test_classify_query_routes_all_categories(route: str, sub_queries: list[str]) -> None:
    """Router returns validated RouteDecision across all four BRD route classes."""
    payload = RouteDecision(
        route=route,  # type: ignore[arg-type]
        reason="matched route",
        sub_queries=sub_queries,
    ).model_dump_json()
    chat = _ScriptedRouterChat([payload])

    decision = classify_query("test query", chat)
    assert decision.route == route
    assert decision.sub_queries == sub_queries


def test_classify_query_falls_back_on_malformed_json() -> None:
    """Malformed model JSON degrades safely to single_retrieval."""
    chat = _ScriptedRouterChat(["not valid json"])

    decision = classify_query("Explain hybrid search", chat)
    assert decision.route == "single_retrieval"
    assert decision.sub_queries == ["Explain hybrid search"]
    assert decision.reason == "fallback_on_malformed_router_output"
