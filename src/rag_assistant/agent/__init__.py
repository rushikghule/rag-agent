"""LangGraph agent orchestration, verification, and guardrails."""

from __future__ import annotations

from rag_assistant.agent.baseline import answer_question, generate_grounded_response
from rag_assistant.agent.graph import (
    AgentRunResult,
    AgentState,
    AgentTraceStep,
    GradeResult,
    RewriteQueryResult,
    VerificationResult,
    build_rag_graph,
    run_agent,
)
from rag_assistant.agent.guardrails import (
    InjectionFinding,
    InjectionScanResult,
    PromptInjectionError,
    format_untrusted_context,
    sanitize_untrusted_text,
    screen_retrieved_chunks,
    screen_text_for_injection,
    screen_tool_call,
)
from rag_assistant.agent.ollama_chat import (
    ChatClient,
    ChatGenerationError,
    ChatMessage,
    OllamaChatClient,
)
from rag_assistant.agent.router import (
    ChatTurn,
    RouteDecision,
    RouteKind,
    StandaloneQueryResult,
    classify_query,
    rewrite_followup_query,
)
from rag_assistant.agent.schemas import (
    Citation,
    CitationValidationError,
    RagResponse,
    validate_citations,
)

__all__ = [
    "AgentRunResult",
    "AgentState",
    "AgentTraceStep",
    "ChatClient",
    "ChatGenerationError",
    "ChatMessage",
    "ChatTurn",
    "Citation",
    "CitationValidationError",
    "GradeResult",
    "InjectionFinding",
    "InjectionScanResult",
    "OllamaChatClient",
    "PromptInjectionError",
    "RagResponse",
    "RewriteQueryResult",
    "RouteDecision",
    "RouteKind",
    "StandaloneQueryResult",
    "VerificationResult",
    "answer_question",
    "build_rag_graph",
    "classify_query",
    "format_untrusted_context",
    "generate_grounded_response",
    "rewrite_followup_query",
    "run_agent",
    "sanitize_untrusted_text",
    "screen_retrieved_chunks",
    "screen_text_for_injection",
    "screen_tool_call",
    "validate_citations",
]
