"""Human-in-the-loop approval via LangGraph interrupt() for sensitive actions (FR-21)."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any, Literal, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import Command, interrupt
from pydantic import BaseModel, Field

from rag_assistant.agent.guardrails import screen_tool_call
from rag_assistant.config import AppSettings, reindex_collection
from rag_assistant.ingest.manifest import ManifestStore
from rag_assistant.retrieve.models import RetrievedChunk
from rag_assistant.retrieve.qdrant_store import QdrantVectorIndex

SensitiveActionType = Literal["delete_document", "reindex_corpus", "write_tool"]
ActionStatus = Literal["pending_approval", "executed", "rejected"]


class SensitiveActionRequest(BaseModel):
    """Request to execute a sensitive corpus or write-capable action."""

    action: SensitiveActionType
    target: str = Field(min_length=1)
    reason: str = ""
    payload: dict[str, Any] = Field(default_factory=dict)


class SensitiveActionOutcome(BaseModel):
    """Result of requesting or resuming a sensitive action."""

    status: ActionStatus
    action: SensitiveActionType
    target: str
    thread_id: str
    detail: str
    approval_payload: dict[str, Any] | None = None


WriteToolHandler = Callable[[SensitiveActionRequest, AppSettings], str]


class _SensitiveActionState(TypedDict, total=False):
    action: SensitiveActionType
    target: str
    reason: str
    payload: dict[str, Any]
    approved: bool
    approval_reason: str
    detail: str
    status: ActionStatus


def _execute_delete_document(target: str, settings: AppSettings) -> str:
    corpus_root = settings.storage.corpus_dir.resolve()
    candidate = (corpus_root / target).resolve()
    if not candidate.is_relative_to(corpus_root) or candidate == corpus_root:
        raise ValueError(f"Unsafe document path '{target}' outside corpus directory")

    rel_path = candidate.relative_to(corpus_root).as_posix()
    manifest_store = ManifestStore(
        settings.storage.qdrant_path,
        settings.storage.collection_name,
    )
    manifest = manifest_store.read()
    entry = manifest.entries.pop(rel_path, None)
    deleted_vectors = 0
    if entry is not None and entry.chunk_ids:
        QdrantVectorIndex(
            qdrant_path=settings.storage.qdrant_path,
            collection_name=settings.storage.collection_name,
            embedding_dimension=settings.ollama.embedding_dimension,
        ).delete_chunks(entry.chunk_ids)
        deleted_vectors = len(entry.chunk_ids)
        manifest_store.write(manifest)

    file_removed = False
    if candidate.is_file():
        candidate.unlink()
        file_removed = True
    sidecar = Path(f"{candidate}.meta.json")
    if sidecar.is_file():
        sidecar.unlink()

    if not file_removed and entry is None:
        return f"No file or manifest entry found for '{rel_path}'."
    return f"Deleted '{rel_path}' (file_removed={file_removed}, vectors_deleted={deleted_vectors})."


def _default_execute(
    request: SensitiveActionRequest,
    settings: AppSettings,
    write_handler: WriteToolHandler | None,
) -> str:
    if request.action == "delete_document":
        return _execute_delete_document(request.target, settings)
    if request.action == "reindex_corpus":
        metadata = reindex_collection(settings)
        ManifestStore(
            settings.storage.qdrant_path,
            settings.storage.collection_name,
        ).delete()
        return (
            f"Reindexed collection '{metadata.collection_name}' "
            f"(dim={metadata.embedding_dimension}, chunk_size={metadata.chunk_size})."
        )
    if request.action == "write_tool":
        if write_handler is None:
            raise ValueError("No write_handler configured for 'write_tool' action")
        return write_handler(request, settings)
    raise ValueError(f"Unsupported sensitive action: {request.action}")


def build_sensitive_action_graph(
    settings: AppSettings,
    *,
    checkpointer: Any,
    retrieved_chunks: Sequence[RetrievedChunk] = (),
    write_handler: WriteToolHandler | None = None,
) -> Any:
    """Build a LangGraph workflow that pauses via interrupt() before mutating state."""
    chunks_snapshot = list(retrieved_chunks)

    def screen_node(state: _SensitiveActionState) -> dict[str, Any]:
        screen_tool_call(
            state["action"],
            {"target": state["target"], **dict(state.get("payload") or {})},
            chunks_snapshot,
        )
        return {}

    def approval_node(state: _SensitiveActionState) -> dict[str, Any]:
        prompt_payload = {
            "action": state["action"],
            "target": state["target"],
            "reason": state.get("reason", ""),
            "payload": dict(state.get("payload") or {}),
        }
        decision = interrupt(prompt_payload)
        if isinstance(decision, dict):
            approved = bool(decision.get("approved", False))
            approval_reason = str(decision.get("reason", ""))
        else:
            approved = bool(decision)
            approval_reason = ""
        return {
            "approved": approved,
            "approval_reason": approval_reason,
        }

    def execute_node(state: _SensitiveActionState) -> dict[str, Any]:
        req = SensitiveActionRequest(
            action=state["action"],
            target=state["target"],
            reason=state.get("reason", ""),
            payload=dict(state.get("payload") or {}),
        )
        detail = _default_execute(req, settings, write_handler)
        return {"status": "executed", "detail": detail}

    def cancel_node(state: _SensitiveActionState) -> dict[str, Any]:
        reason = state.get("approval_reason") or "Human reviewer declined action"
        return {
            "status": "rejected",
            "detail": f"Action '{state['action']}' on '{state['target']}' rejected: {reason}",
        }

    def _route_after_approval(state: _SensitiveActionState) -> str:
        return "execute" if state.get("approved") else "cancel"

    graph = StateGraph(_SensitiveActionState)
    graph.add_node("screen", screen_node)
    graph.add_node("approve", approval_node)
    graph.add_node("execute", execute_node)
    graph.add_node("cancel", cancel_node)

    graph.set_entry_point("screen")
    graph.add_edge("screen", "approve")
    graph.add_conditional_edges(
        "approve",
        _route_after_approval,
        {"execute": "execute", "cancel": "cancel"},
    )
    graph.add_edge("execute", END)
    graph.add_edge("cancel", END)

    return graph.compile(checkpointer=checkpointer)


def _outcome_from_result(
    raw_result: dict[str, Any],
    *,
    action: SensitiveActionType,
    target: str,
    thread_id: str,
) -> SensitiveActionOutcome:
    interrupts = raw_result.get("__interrupt__")
    if interrupts:
        first = interrupts[0]
        payload = getattr(first, "value", first)
        return SensitiveActionOutcome(
            status="pending_approval",
            action=action,
            target=target,
            thread_id=thread_id,
            detail=f"Awaiting explicit approval for '{action}' on '{target}'.",
            approval_payload=payload if isinstance(payload, dict) else {"value": payload},
        )
    return SensitiveActionOutcome(
        status=raw_result["status"],
        action=action,
        target=target,
        thread_id=thread_id,
        detail=str(raw_result["detail"]),
    )


def request_sensitive_action(
    request: SensitiveActionRequest,
    settings: AppSettings,
    *,
    checkpointer: Any,
    thread_id: str,
    retrieved_chunks: Sequence[RetrievedChunk] = (),
    write_handler: WriteToolHandler | None = None,
) -> SensitiveActionOutcome:
    """Start a sensitive action workflow and pause at LangGraph interrupt()."""
    if not thread_id.strip():
        raise ValueError("thread_id must not be empty")
    compiled = build_sensitive_action_graph(
        settings,
        checkpointer=checkpointer,
        retrieved_chunks=retrieved_chunks,
        write_handler=write_handler,
    )
    config = {"configurable": {"thread_id": thread_id}}
    raw_result = compiled.invoke(
        {
            "action": request.action,
            "target": request.target,
            "reason": request.reason,
            "payload": dict(request.payload),
        },
        config=config,
    )
    return _outcome_from_result(
        raw_result,
        action=request.action,
        target=request.target,
        thread_id=thread_id,
    )


def resume_sensitive_action(
    thread_id: str,
    *,
    approved: bool,
    reason: str = "",
    settings: AppSettings,
    checkpointer: Any,
    write_handler: WriteToolHandler | None = None,
) -> SensitiveActionOutcome:
    """Resume an interrupted sensitive action on ``thread_id`` with explicit human decision."""
    if not thread_id.strip():
        raise ValueError("thread_id must not be empty")
    compiled = build_sensitive_action_graph(
        settings,
        checkpointer=checkpointer,
        write_handler=write_handler,
    )
    config = {"configurable": {"thread_id": thread_id}}
    snapshot = compiled.get_state(config)
    values = snapshot.values if snapshot else {}
    action: SensitiveActionType = values.get("action", "write_tool")
    target = str(values.get("target", ""))
    raw_result = compiled.invoke(
        Command(resume={"approved": approved, "reason": reason}),
        config=config,
    )
    return _outcome_from_result(
        raw_result,
        action=action,
        target=target,
        thread_id=thread_id,
    )
