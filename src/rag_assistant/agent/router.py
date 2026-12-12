"""Multi-turn standalone query rewriter and query route classifier (FR-5 / FR-17)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, Field, ValidationError, model_validator

from rag_assistant.agent.ollama_chat import ChatClient, ChatMessage

RouteKind = Literal["direct_answer", "single_retrieval", "multi_hop_retrieval", "out_of_scope"]


class ChatTurn(BaseModel):
    """Single historical user or assistant turn for multi-turn contextualization."""

    role: Literal["user", "assistant"]
    content: str = Field(min_length=1)


class StandaloneQueryResult(BaseModel):
    """Structured output for follow-up query rewriting."""

    standalone_query: str = Field(min_length=1)


class RouteDecision(BaseModel):
    """Structured output classifying a query's execution strategy."""

    route: RouteKind
    reason: str = Field(min_length=1)
    sub_queries: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _normalize_sub_queries(self) -> RouteDecision:
        cleaned = [sq.strip() for sq in self.sub_queries if sq.strip()]
        self.sub_queries = cleaned[:4]
        return self


_REWRITE_SYSTEM_PROMPT = (
    "Rewrite the latest user follow-up question into a self-contained standalone search query "
    "using the conversation history. Resolve pronouns and implicit references without answering "
    "the question. Return JSON matching StandaloneQueryResult."
)

_ROUTER_SYSTEM_PROMPT = (
    "Classify the query into one route:\n"
    "- direct_answer: greeting or meta-chat\n"
    "- single_retrieval: factual question answerable in one search\n"
    "- multi_hop_retrieval: comparison or multi-part query (2-3 sub_queries)\n"
    "- out_of_scope: live weather/stocks/unsafe commands\n"
    "Return RouteDecision JSON. Keep reason <= 5 words; omit sub_queries unless multi_hop."
)


def rewrite_followup_query(
    query: str,
    history: Sequence[ChatTurn],
    chat_client: ChatClient,
) -> str:
    """Rewrite a follow-up question into a standalone query when conversation history exists."""
    stripped = query.strip()
    if not stripped:
        raise ValueError("Query must not be empty")
    if not history:
        return stripped

    history_lines = "\n".join(f"{turn.role.upper()}: {turn.content}" for turn in history[-6:])
    messages = [
        ChatMessage(role="system", content=_REWRITE_SYSTEM_PROMPT),
        ChatMessage(
            role="user",
            content=f"Conversation History:\n{history_lines}\n\nFollow-up Question: {stripped}",
        ),
    ]
    raw = chat_client.chat(messages, json_schema=StandaloneQueryResult.model_json_schema())
    try:
        parsed = StandaloneQueryResult.model_validate_json(raw)
        rewritten = parsed.standalone_query.strip()
        return rewritten or stripped
    except ValidationError:
        return stripped


def classify_query(standalone_query: str, chat_client: ChatClient) -> RouteDecision:
    """Classify a standalone query into direct, single retrieval, multi-hop, or out-of-scope."""
    stripped = standalone_query.strip()
    if not stripped:
        raise ValueError("standalone_query must not be empty")

    messages = [
        ChatMessage(role="system", content=_ROUTER_SYSTEM_PROMPT),
        ChatMessage(role="user", content=f"Query: {stripped}"),
    ]
    raw = chat_client.chat(messages, json_schema=RouteDecision.model_json_schema())
    try:
        decision = RouteDecision.model_validate_json(raw)
    except ValidationError:
        return RouteDecision(
            route="single_retrieval",
            reason="fallback_on_malformed_router_output",
            sub_queries=[stripped],
        )

    if decision.route == "multi_hop_retrieval" and not decision.sub_queries:
        return decision.model_copy(update={"sub_queries": [stripped]})
    if decision.route == "single_retrieval" and not decision.sub_queries:
        return decision.model_copy(update={"sub_queries": [stripped]})
    return decision
