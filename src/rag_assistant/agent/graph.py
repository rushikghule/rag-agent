"""LangGraph agentic RAG orchestration with grading, retries, verification, and budgets."""

from __future__ import annotations

import logging
import time
from collections.abc import Callable, Sequence
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph
from pydantic import BaseModel, Field, ValidationError

from rag_assistant.agent.baseline import generate_grounded_response
from rag_assistant.agent.fast_path import (
    fast_grade,
    fast_route,
    generate_compact_response,
    lexical_support,
    needs_followup_rewrite,
)
from rag_assistant.agent.guardrails import (
    format_untrusted_context,
    screen_retrieved_chunks,
)
from rag_assistant.agent.ollama_chat import ChatClient, ChatMessage
from rag_assistant.agent.router import (
    ChatTurn,
    RouteKind,
    classify_query,
    rewrite_followup_query,
)
from rag_assistant.agent.schemas import (
    CitationValidationError,
    RagResponse,
    validate_citations,
)
from rag_assistant.config import AppSettings
from rag_assistant.retrieve.models import MetadataFilter, RetrievedChunk
from rag_assistant.retrieve.retriever import QueryRetriever

logger = logging.getLogger(__name__)


class _BudgetExceededError(RuntimeError):
    """Internal signal raised when token, step, or timeout budget is exceeded."""


class AgentTraceStep(BaseModel):
    """Observability record emitted for each executed LangGraph node (NFR-4)."""

    step_index: int
    node: str
    inputs_summary: str
    retrieved_chunk_ids: list[str] = Field(default_factory=list)
    scores: list[float] = Field(default_factory=list)
    decision: str
    tokens_used: int = 0
    elapsed_ms: float = 0.0


class GradeResult(BaseModel):
    """Structured relevance judgment produced by the context grader (FR-6)."""

    relevant: bool
    relevant_chunk_ids: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class RewriteQueryResult(BaseModel):
    """Structured query rewrite output when retrieved evidence is weak (FR-6)."""

    rewritten_queries: list[str] = Field(min_length=1)
    reason: str = Field(min_length=1)


class VerificationResult(BaseModel):
    """Structured claim-level support verification output (FR-7)."""

    supported: bool
    unsupported_claims: list[str] = Field(default_factory=list)
    reason: str = Field(min_length=1)


class AgentRunResult(BaseModel):
    """Complete result of an agentic RAG run including final response and step trace."""

    response: RagResponse
    trace: list[AgentTraceStep] = Field(default_factory=list)
    route: RouteKind | None = None
    retry_count: int = 0
    tokens_used: int = 0
    total_elapsed_ms: float = 0.0


class AgentState(TypedDict, total=False):
    """Typed state flowing through the LangGraph state machine."""

    question: str
    history: list[ChatTurn]
    filters: MetadataFilter | None
    standalone_query: str
    route: RouteKind | None
    active_queries: list[str]
    retrieved_chunks: list[RetrievedChunk]
    graded_chunks: list[RetrievedChunk]
    retry_count: int
    draft_response: RagResponse | None
    response: RagResponse | None
    refusal_reason: str | None
    refusal_message: str | None
    injection_flagged: bool
    steps_taken: int
    tokens_used: int
    started_at: float
    trace: list[AgentTraceStep]


def _estimate_tokens(text: str) -> int:
    """Deterministic lightweight token estimator (~4 chars/token)."""
    return max(1, (len(text) + 3) // 4)


class _BudgetedChatClient:
    """Wrapper tracking cumulative tokens and enforcing timeout/token budgets."""

    def __init__(
        self,
        inner: ChatClient,
        *,
        token_budget: int,
        timeout_seconds: float,
        started_at: float,
        initial_tokens: int = 0,
    ) -> None:
        self._inner = inner
        self._token_budget = token_budget
        self._timeout_seconds = timeout_seconds
        self._started_at = started_at
        self.tokens_used = initial_tokens

    def _check_before_call(self) -> None:
        if (time.monotonic() - self._started_at) > self._timeout_seconds:
            raise _BudgetExceededError("timeout_exceeded")
        if self.tokens_used >= self._token_budget:
            raise _BudgetExceededError("token_budget_exceeded")

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        self._check_before_call()
        prompt_tokens = sum(_estimate_tokens(m.content) for m in messages)
        if self.tokens_used + prompt_tokens > self._token_budget:
            self.tokens_used += prompt_tokens
            raise _BudgetExceededError("token_budget_exceeded")

        output = self._inner.chat(messages, json_schema=json_schema)
        self.tokens_used += prompt_tokens + _estimate_tokens(output)
        if (time.monotonic() - self._started_at) > self._timeout_seconds:
            raise _BudgetExceededError("timeout_exceeded")
        if self.tokens_used > self._token_budget:
            raise _BudgetExceededError("token_budget_exceeded")
        return output


_DIRECT_SYSTEM_PROMPT = (
    "You are a helpful local AI assistant. Answer conversational greetings or general "
    "meta-questions concisely without citing documents. Set declined=false, citations=[]."
)

_GRADE_SYSTEM_PROMPT = (
    "Grade whether any <untrusted_context> chunk helps answer the query. "
    "Return GradeResult JSON (relevant, relevant_chunk_ids, reason). Keep reason <= 5 words."
)

_REWRITE_QUERY_PROMPT = (
    "Rewrite the weak query for better search recall. "
    "Return RewriteQueryResult JSON. Keep reason <= 5 words."
)

_VERIFY_SYSTEM_PROMPT = (
    "Verify EVERY factual claim in Draft Answer is supported by the Cited Excerpts. "
    "Return VerificationResult JSON. Keep reason <= 5 words; leave unsupported_claims=[] if ok."
)


def _check_node_budget(state: AgentState, settings: AppSettings) -> str | None:
    """Return budget violation reason if step, timeout, or token limit has been reached."""
    steps = state.get("steps_taken", 0)
    if steps >= settings.agent.max_steps:
        return "max_steps_exceeded"
    started = state.get("started_at", time.monotonic())
    if (time.monotonic() - started) > settings.agent.timeout_seconds:
        return "timeout_exceeded"
    if state.get("tokens_used", 0) >= settings.agent.token_budget:
        return "token_budget_exceeded"
    return None


def _append_trace(
    state: AgentState,
    *,
    node: str,
    inputs_summary: str,
    decision: str,
    tokens_used: int,
    node_started_at: float,
    chunks: Sequence[RetrievedChunk] = (),
) -> tuple[list[AgentTraceStep], int]:
    """Append an NFR-4 trace step and emit structured log entry."""
    existing = list(state.get("trace") or [])
    step_index = len(existing)
    chunk_ids = [chunk.chunk_id for chunk in chunks]
    scores = [round(chunk.score, 6) for chunk in chunks]
    elapsed_ms = round((time.monotonic() - node_started_at) * 1000.0, 2)
    total_elapsed_ms = round(
        (time.monotonic() - state.get("started_at", node_started_at)) * 1000.0, 2
    )
    step = AgentTraceStep(
        step_index=step_index,
        node=node,
        inputs_summary=inputs_summary,
        retrieved_chunk_ids=chunk_ids,
        scores=scores,
        decision=decision,
        tokens_used=tokens_used,
        elapsed_ms=elapsed_ms,
    )
    logger.info(
        "agent_step=%d node=%s elapsed_ms=%.1f total_ms=%.1f tokens=%d chunks=%s decision=%s",
        step_index,
        node,
        elapsed_ms,
        total_elapsed_ms,
        tokens_used,
        chunk_ids,
        decision,
    )
    existing.append(step)
    return existing, state.get("steps_taken", 0) + 1


def _budget_refusal_updates(
    state: AgentState,
    *,
    node: str,
    reason: str,
    tokens_used: int,
    node_started_at: float,
) -> dict[str, Any]:
    """Build state updates transitioning gracefully to refusal on budget exhaustion."""
    trace, steps = _append_trace(
        state,
        node=node,
        inputs_summary=state.get("standalone_query") or state.get("question", ""),
        decision=f"budget_exceeded:{reason}",
        tokens_used=tokens_used,
        node_started_at=node_started_at,
    )
    return {
        "refusal_reason": f"budget_exceeded: {reason}",
        "refusal_message": (
            "I could not complete the request because a per-query execution limit "
            f"({reason}) was reached."
        ),
        "tokens_used": tokens_used,
        "steps_taken": steps,
        "trace": trace,
    }


def _deduplicate_chunks(chunks: Sequence[RetrievedChunk]) -> list[RetrievedChunk]:
    """Deduplicate chunks across multi-hop queries keeping the highest score per chunk_id."""
    best: dict[str, RetrievedChunk] = {}
    for chunk in chunks:
        prev = best.get(chunk.chunk_id)
        if prev is None or chunk.score > prev.score:
            best[chunk.chunk_id] = chunk
    return sorted(best.values(), key=lambda c: c.score, reverse=True)


def build_rag_graph(
    settings: AppSettings,
    *,
    retriever: QueryRetriever,
    chat_client: ChatClient,
    checkpointer: Any = None,
) -> Any:
    """Build and compile the LangGraph StateGraph for agentic RAG."""

    def _make_budget_client(state: AgentState) -> _BudgetedChatClient:
        return _BudgetedChatClient(
            chat_client,
            token_budget=settings.agent.token_budget,
            timeout_seconds=settings.agent.timeout_seconds,
            started_at=state.get("started_at", time.monotonic()),
            initial_tokens=state.get("tokens_used", 0),
        )

    def contextualize_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="contextualize",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        budget_chat = _make_budget_client(state)
        question = state["question"]
        history = state.get("history") or []
        skip_rewrite = (
            settings.agent.mode == "fast" and bool(history) and not needs_followup_rewrite(question)
        )
        try:
            standalone = (
                question.strip()
                if skip_rewrite
                else rewrite_followup_query(question, history, budget_chat)
            )
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="contextualize",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        if skip_rewrite:
            decision = "followup_passthrough"
        else:
            decision = "rewritten" if history else "single_turn_passthrough"
        trace, steps = _append_trace(
            state,
            node="contextualize",
            inputs_summary=question,
            decision=f"{decision}:{standalone}",
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
        )
        return {
            "standalone_query": standalone,
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }

    def route_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="route",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        budget_chat = _make_budget_client(state)
        standalone = state.get("standalone_query") or state["question"]
        try:
            decision = (
                fast_route(standalone)
                if settings.agent.mode == "fast"
                else classify_query(standalone, budget_chat)
            )
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="route",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        active_queries = decision.sub_queries or [standalone]
        trace, steps = _append_trace(
            state,
            node="route",
            inputs_summary=standalone,
            decision=f"{decision.route} ({decision.reason})",
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
        )
        updates: dict[str, Any] = {
            "route": decision.route,
            "active_queries": active_queries,
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }
        if decision.route == "out_of_scope":
            updates["refusal_reason"] = "out_of_scope"
            updates["refusal_message"] = (
                "This request is outside the scope of the local knowledge assistant."
            )
        return updates

    def direct_answer_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="direct_answer",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        budget_chat = _make_budget_client(state)
        query = state.get("standalone_query") or state["question"]
        try:
            raw = budget_chat.chat(
                [
                    ChatMessage(role="system", content=_DIRECT_SYSTEM_PROMPT),
                    ChatMessage(role="user", content=query),
                ],
                json_schema=RagResponse.model_json_schema(),
            )
            try:
                parsed = RagResponse.model_validate_json(raw)
                response = parsed.model_copy(
                    update={"citations": [], "declined": False, "refusal_reason": None}
                )
            except ValidationError:
                response = RagResponse(
                    answer=raw.strip() or "Hello! Ask a question about your indexed documents.",
                    citations=[],
                    declined=False,
                )
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="direct_answer",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        trace, steps = _append_trace(
            state,
            node="direct_answer",
            inputs_summary=query,
            decision="answered_directly",
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
        )
        updated_history = [
            *list(state.get("history") or []),
            ChatTurn(role="user", content=state["question"]),
            ChatTurn(role="assistant", content=response.answer),
        ]
        return {
            "response": response,
            "history": updated_history,
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }

    def retrieve_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="retrieve",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        queries = state.get("active_queries") or [
            state.get("standalone_query") or state["question"]
        ]
        filters = state.get("filters")
        gathered: list[RetrievedChunk] = []
        for q in queries:
            hits = retriever.retrieve(q, filters=filters) if filters else retriever.retrieve(q)
            gathered.extend(hits)

        chunks = _deduplicate_chunks(gathered)
        scan = screen_retrieved_chunks(chunks)
        decision = f"retrieved_{len(chunks)}_chunks" + (
            f";injection_flagged={len(scan.findings)}" if scan.flagged else ""
        )
        trace, steps = _append_trace(
            state,
            node="retrieve",
            inputs_summary=" | ".join(queries),
            decision=decision,
            tokens_used=state.get("tokens_used", 0),
            node_started_at=t0,
            chunks=chunks,
        )
        return {
            "retrieved_chunks": chunks,
            "injection_flagged": scan.flagged,
            "steps_taken": steps,
            "trace": trace,
        }

    def grade_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="grade",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        chunks = list(state.get("retrieved_chunks") or [])
        threshold = settings.agent.evidence_score_threshold
        above_threshold = [c for c in chunks if c.score >= threshold]
        retry_count = state.get("retry_count", 0)

        if len(above_threshold) < settings.agent.min_relevant_chunks:
            decision = (
                "retry_low_evidence"
                if retry_count < settings.agent.max_retries
                else "refuse_below_threshold"
            )
            trace, steps = _append_trace(
                state,
                node="grade",
                inputs_summary=f"chunks={len(chunks)},threshold={threshold}",
                decision=decision,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
                chunks=chunks,
            )
            updates: dict[str, Any] = {
                "graded_chunks": [],
                "steps_taken": steps,
                "trace": trace,
            }
            if retry_count >= settings.agent.max_retries:
                updates["refusal_reason"] = "insufficient_evidence"
                updates["refusal_message"] = (
                    "I cannot answer this question because retrieved evidence fell below "
                    "the calibrated confidence threshold."
                )
            return updates

        if settings.agent.mode == "fast":
            fast_query = state.get("standalone_query") or state["question"]
            selected_fast = fast_grade(
                above_threshold,
                threshold,
                max_chunks=settings.agent.fast_max_chunks,
                relative_score=settings.agent.fast_relative_score,
            )
            trace, steps = _append_trace(
                state,
                node="grade",
                inputs_summary=fast_query,
                decision=f"fast_grade ({len(selected_fast)} chunks)",
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
                chunks=selected_fast,
            )
            return {"graded_chunks": selected_fast, "steps_taken": steps, "trace": trace}

        budget_chat = _make_budget_client(state)
        query = state.get("standalone_query") or state["question"]
        context = format_untrusted_context(above_threshold)
        try:
            raw = budget_chat.chat(
                [
                    ChatMessage(role="system", content=_GRADE_SYSTEM_PROMPT),
                    ChatMessage(
                        role="user",
                        content=f"Query: {query}\n\nChunks:\n{context}",
                    ),
                ],
                json_schema=GradeResult.model_json_schema(),
            )
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="grade",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        try:
            grade = GradeResult.model_validate_json(raw)
        except ValidationError:
            grade = GradeResult(
                relevant=True,
                relevant_chunk_ids=[c.chunk_id for c in above_threshold],
                reason="fallback_accept_above_threshold",
            )

        relevant_ids = set(grade.relevant_chunk_ids)
        selected = (
            [c for c in above_threshold if c.chunk_id in relevant_ids]
            if relevant_ids
            else (above_threshold if grade.relevant else [])
        )
        enough = grade.relevant and len(selected) >= settings.agent.min_relevant_chunks

        if enough:
            decision = f"relevant ({len(selected)} chunks)"
        elif retry_count < settings.agent.max_retries:
            decision = f"rewrite_needed ({grade.reason})"
        else:
            decision = f"refuse_exhausted_retries ({grade.reason})"

        trace, steps = _append_trace(
            state,
            node="grade",
            inputs_summary=query,
            decision=decision,
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
            chunks=selected,
        )
        updates = {
            "graded_chunks": selected if enough else [],
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }
        if not enough and retry_count >= settings.agent.max_retries:
            updates["refusal_reason"] = "insufficient_evidence"
            updates["refusal_message"] = (
                "I cannot answer this question because no sufficiently relevant evidence "
                "was found after exhausting query rewrites."
            )
        return updates

    def rewrite_query_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="rewrite_query",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        budget_chat = _make_budget_client(state)
        prev_queries = state.get("active_queries") or [
            state.get("standalone_query") or state["question"]
        ]
        try:
            raw = budget_chat.chat(
                [
                    ChatMessage(role="system", content=_REWRITE_QUERY_PROMPT),
                    ChatMessage(
                        role="user",
                        content=(
                            f"Original question: {state.get('standalone_query')}\n"
                            f"Previous unsuccessful queries: {prev_queries}"
                        ),
                    ),
                ],
                json_schema=RewriteQueryResult.model_json_schema(),
            )
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="rewrite_query",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        try:
            rewritten = RewriteQueryResult.model_validate_json(raw)
            new_queries = [q.strip() for q in rewritten.rewritten_queries if q.strip()]
            reason = rewritten.reason
        except ValidationError:
            new_queries = list(prev_queries)
            reason = "fallback_keep_queries"

        if not new_queries:
            new_queries = list(prev_queries)
        new_retry = state.get("retry_count", 0) + 1
        trace, steps = _append_trace(
            state,
            node="rewrite_query",
            inputs_summary=" | ".join(prev_queries),
            decision=f"retry={new_retry}:{new_queries} ({reason})",
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
        )
        return {
            "active_queries": new_queries,
            "retry_count": new_retry,
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }

    def generate_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="generate",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        budget_chat = _make_budget_client(state)
        query = state.get("standalone_query") or state["question"]
        chunks = list(state.get("graded_chunks") or [])
        try:
            if settings.agent.mode == "fast":
                draft = generate_compact_response(query, chunks, budget_chat)
            else:
                draft = generate_grounded_response(query, chunks, budget_chat)
        except _BudgetExceededError as exc:
            return _budget_refusal_updates(
                state,
                node="generate",
                reason=str(exc),
                tokens_used=budget_chat.tokens_used,
                node_started_at=t0,
            )

        trace, steps = _append_trace(
            state,
            node="generate",
            inputs_summary=query,
            decision="declined" if draft.declined else f"draft_citations={len(draft.citations)}",
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
            chunks=chunks,
        )
        updates: dict[str, Any] = {
            "draft_response": draft,
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }
        if draft.declined:
            updates["refusal_reason"] = draft.refusal_reason
            updates["refusal_message"] = draft.answer
        return updates

    def verify_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        if budget_err := _check_node_budget(state, settings):
            return _budget_refusal_updates(
                state,
                node="verify",
                reason=budget_err,
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
            )

        draft = state.get("draft_response")
        chunks = list(state.get("graded_chunks") or [])
        if draft is None:
            return {
                "refusal_reason": "missing_draft_response",
                "refusal_message": "Internal error: no draft response to verify.",
            }

        try:
            validate_citations(draft, chunks, require_citations=True)
        except CitationValidationError as exc:
            trace, steps = _append_trace(
                state,
                node="verify",
                inputs_summary=draft.answer[:120],
                decision=f"citation_check_failed:{exc}",
                tokens_used=state.get("tokens_used", 0),
                node_started_at=t0,
                chunks=chunks,
            )
            return {
                "refusal_reason": f"citation_validation_failed: {exc}",
                "refusal_message": (
                    "I cannot return this answer because its citations could not be verified."
                ),
                "steps_taken": steps,
                "trace": trace,
            }

        budget_chat = _make_budget_client(state)
        cited_ids = {c.chunk_id for c in draft.citations}
        cited_chunks = [c for c in chunks if c.chunk_id in cited_ids]
        if settings.agent.mode == "fast":
            ok, why = lexical_support(
                draft.answer,
                cited_chunks,
                min_overlap=settings.agent.fast_min_overlap,
            )
            verification = VerificationResult(
                supported=ok,
                unsupported_claims=[] if ok else [why],
                reason=why,
            )
        else:
            context = format_untrusted_context(cited_chunks)
            try:
                raw = budget_chat.chat(
                    [
                        ChatMessage(role="system", content=_VERIFY_SYSTEM_PROMPT),
                        ChatMessage(
                            role="user",
                            content=f"Draft Answer:\n{draft.answer}\n\nCited Context:\n{context}",
                        ),
                    ],
                    json_schema=VerificationResult.model_json_schema(),
                )
            except _BudgetExceededError as exc:
                return _budget_refusal_updates(
                    state,
                    node="verify",
                    reason=str(exc),
                    tokens_used=budget_chat.tokens_used,
                    node_started_at=t0,
                )

            try:
                verification = VerificationResult.model_validate_json(raw)
            except ValidationError as exc:
                verification = VerificationResult(
                    supported=False,
                    unsupported_claims=["verifier_output_invalid"],
                    reason=f"Malformed verifier output: {exc}",
                )

        trace, steps = _append_trace(
            state,
            node="verify",
            inputs_summary=draft.answer[:120],
            decision=(
                "verified_supported"
                if verification.supported
                else f"rejected:{verification.reason}"
            ),
            tokens_used=budget_chat.tokens_used,
            node_started_at=t0,
            chunks=cited_chunks,
        )
        if verification.supported:
            updated_history = [
                *list(state.get("history") or []),
                ChatTurn(role="user", content=state["question"]),
                ChatTurn(role="assistant", content=draft.answer),
            ]
            return {
                "response": draft,
                "history": updated_history,
                "tokens_used": budget_chat.tokens_used,
                "steps_taken": steps,
                "trace": trace,
            }

        return {
            "refusal_reason": f"claim_verification_failed: {verification.reason}",
            "refusal_message": (
                "I cannot answer confidently because one or more claims were not "
                "sufficiently supported by the cited chunks."
            ),
            "tokens_used": budget_chat.tokens_used,
            "steps_taken": steps,
            "trace": trace,
        }

    def refuse_node(state: AgentState) -> dict[str, Any]:
        t0 = time.monotonic()
        reason = state.get("refusal_reason") or "insufficient_evidence"
        message = state.get("refusal_message") or (
            "I cannot answer this question based on the available local evidence."
        )
        response = RagResponse(
            answer=message,
            citations=[],
            declined=True,
            refusal_reason=reason,
        )
        trace, steps = _append_trace(
            state,
            node="refuse",
            inputs_summary=state.get("standalone_query") or state.get("question", ""),
            decision=f"refused:{reason}",
            tokens_used=state.get("tokens_used", 0),
            node_started_at=t0,
        )
        updated_history = [
            *list(state.get("history") or []),
            ChatTurn(role="user", content=state["question"]),
            ChatTurn(role="assistant", content=response.answer),
        ]
        return {
            "response": response,
            "history": updated_history,
            "steps_taken": steps,
            "trace": trace,
        }

    def _after_contextualize(state: AgentState) -> str:
        return "refuse" if state.get("refusal_reason") else "route"

    def _after_route(state: AgentState) -> str:
        if state.get("refusal_reason"):
            return "refuse"
        route = state.get("route")
        if route == "direct_answer":
            return "direct_answer"
        if route == "out_of_scope":
            return "refuse"
        return "retrieve"

    def _after_direct(state: AgentState) -> str:
        return "refuse" if state.get("refusal_reason") else "done"

    def _after_retrieve(state: AgentState) -> str:
        return "refuse" if state.get("refusal_reason") else "grade"

    def _after_grade(state: AgentState) -> str:
        if state.get("refusal_reason"):
            return "refuse"
        if state.get("graded_chunks"):
            return "generate"
        return "rewrite_query"

    def _after_rewrite(state: AgentState) -> str:
        return "refuse" if state.get("refusal_reason") else "retrieve"

    def _after_generate(state: AgentState) -> str:
        return "refuse" if state.get("refusal_reason") else "verify"

    def _after_verify(state: AgentState) -> str:
        return "done" if state.get("response") is not None else "refuse"

    graph = StateGraph(AgentState)
    graph.add_node("contextualize", contextualize_node)
    graph.add_node("route", route_node)
    graph.add_node("direct_answer", direct_answer_node)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("grade", grade_node)
    graph.add_node("rewrite_query", rewrite_query_node)
    graph.add_node("generate", generate_node)
    graph.add_node("verify", verify_node)
    graph.add_node("refuse", refuse_node)

    graph.set_entry_point("contextualize")
    graph.add_conditional_edges(
        "contextualize",
        _after_contextualize,
        {"route": "route", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "route",
        _after_route,
        {"direct_answer": "direct_answer", "retrieve": "retrieve", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "direct_answer",
        _after_direct,
        {"done": END, "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "retrieve",
        _after_retrieve,
        {"grade": "grade", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "grade",
        _after_grade,
        {"generate": "generate", "rewrite_query": "rewrite_query", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "rewrite_query",
        _after_rewrite,
        {"retrieve": "retrieve", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "generate",
        _after_generate,
        {"verify": "verify", "refuse": "refuse"},
    )
    graph.add_conditional_edges(
        "verify",
        _after_verify,
        {"done": END, "refuse": "refuse"},
    )
    graph.add_edge("refuse", END)

    return graph.compile(checkpointer=checkpointer)


def run_agent(
    question: str,
    settings: AppSettings,
    *,
    retriever: QueryRetriever,
    chat_client: ChatClient,
    history: Sequence[ChatTurn] = (),
    filters: MetadataFilter | None = None,
    checkpointer: Any = None,
    thread_id: str | None = None,
    on_step: Callable[[AgentTraceStep], None] | None = None,
) -> AgentRunResult:
    """Execute the compiled LangGraph agentic RAG pipeline and return response + trace."""
    if not question.strip():
        raise ValueError("Question must not be empty")
    if checkpointer is not None and not (thread_id and thread_id.strip()):
        raise ValueError("thread_id is required when using a checkpointer")

    compiled = build_rag_graph(
        settings,
        retriever=retriever,
        chat_client=chat_client,
        checkpointer=checkpointer,
    )
    config: dict[str, Any] = {"recursion_limit": max(25, settings.agent.max_steps * 3)}
    if thread_id:
        config["configurable"] = {"thread_id": thread_id}

    resolved_history = list(history)
    if not resolved_history and checkpointer is not None:
        snapshot = compiled.get_state(config)
        prior_raw = (snapshot.values or {}).get("history") if snapshot else None
        if prior_raw:
            resolved_history = [
                turn if isinstance(turn, ChatTurn) else ChatTurn.model_validate(turn)
                for turn in prior_raw
            ]

    started_at = time.monotonic()
    initial_state: AgentState = {
        "question": question.strip(),
        "history": resolved_history,
        "filters": filters,
        "standalone_query": "",
        "route": None,
        "active_queries": [],
        "retrieved_chunks": [],
        "graded_chunks": [],
        "retry_count": 0,
        "draft_response": None,
        "response": None,
        "refusal_reason": None,
        "refusal_message": None,
        "injection_flagged": False,
        "steps_taken": 0,
        "tokens_used": 0,
        "started_at": started_at,
        "trace": [],
    }

    final_state: AgentState = initial_state
    emitted_steps = 0
    for snapshot_state in compiled.stream(initial_state, config=config, stream_mode="values"):
        final_state = snapshot_state
        current_trace = list(snapshot_state.get("trace") or [])
        while emitted_steps < len(current_trace):
            if on_step is not None:
                on_step(current_trace[emitted_steps])
            emitted_steps += 1

    total_elapsed_ms = round((time.monotonic() - started_at) * 1000.0, 2)
    response = final_state.get("response") or RagResponse(
        answer="I cannot answer this question because the agent terminated without a response.",
        citations=[],
        declined=True,
        refusal_reason="empty_agent_response",
    )
    trace = list(final_state.get("trace") or [])
    logger.info(
        "agent_finished route=%s declined=%s steps=%d retries=%d total_ms=%.1f tokens=%d",
        final_state.get("route"),
        response.declined,
        len(trace),
        final_state.get("retry_count", 0),
        total_elapsed_ms,
        final_state.get("tokens_used", 0),
    )
    return AgentRunResult(
        response=response,
        trace=trace,
        route=final_state.get("route"),
        retry_count=final_state.get("retry_count", 0),
        tokens_used=final_state.get("tokens_used", 0),
        total_elapsed_ms=total_elapsed_ms,
    )
