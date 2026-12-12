"""LangGraph agent orchestration, verification, persistence, and guardrails."""

from __future__ import annotations

from rag_assistant.agent.baseline import answer_question, generate_grounded_response
from rag_assistant.agent.checkpointing import checkpoint_db_path, open_sqlite_checkpointer
from rag_assistant.agent.fast_path import (
    fast_grade,
    fast_route,
    generate_compact_response,
    lexical_support,
)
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
from rag_assistant.agent.sensitive_actions import (
    ActionStatus,
    SensitiveActionOutcome,
    SensitiveActionRequest,
    SensitiveActionType,
    WriteToolHandler,
    build_sensitive_action_graph,
    request_sensitive_action,
    resume_sensitive_action,
)

__all__ = [
    "ActionStatus",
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
    "SensitiveActionOutcome",
    "SensitiveActionRequest",
    "SensitiveActionType",
    "StandaloneQueryResult",
    "VerificationResult",
    "WriteToolHandler",
    "answer_question",
    "build_rag_graph",
    "build_sensitive_action_graph",
    "checkpoint_db_path",
    "classify_query",
    "fast_grade",
    "fast_route",
    "format_untrusted_context",
    "generate_compact_response",
    "generate_grounded_response",
    "lexical_support",
    "open_sqlite_checkpointer",
    "request_sensitive_action",
    "resume_sensitive_action",
    "rewrite_followup_query",
    "run_agent",
    "sanitize_untrusted_text",
    "screen_retrieved_chunks",
    "screen_text_for_injection",
    "screen_tool_call",
    "validate_citations",
]
