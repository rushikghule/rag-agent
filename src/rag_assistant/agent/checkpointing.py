"""Persistent SQLite checkpointing helpers for LangGraph sessions (FR-11)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.serde.jsonplus import JsonPlusSerializer
from langgraph.checkpoint.sqlite import SqliteSaver

from rag_assistant.config import AppSettings

# Types stored in checkpoints; allow-listed so LangGraph does not warn about (and in a future
# version block) deserializing them.
ALLOWED_MSGPACK_MODULES: tuple[tuple[str, str], ...] = (
    ("rag_assistant.agent.router", "ChatTurn"),
    ("rag_assistant.agent.schemas", "RagResponse"),
    ("rag_assistant.agent.schemas", "Citation"),
    ("rag_assistant.agent.graph", "AgentTraceStep"),
    ("rag_assistant.retrieve.models", "RetrievedChunk"),
    ("rag_assistant.retrieve.models", "MetadataFilter"),
)


def checkpoint_db_path(settings: AppSettings) -> Path:
    """Return path to the SQLite checkpoint database for the active profile."""
    return settings.storage.qdrant_path / "checkpoints.sqlite3"


@contextmanager
def open_sqlite_checkpointer(settings: AppSettings) -> Iterator[SqliteSaver]:
    """Open a thread-safe SQLite LangGraph checkpointer and close it cleanly."""
    db_path = checkpoint_db_path(settings)
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    try:
        serde = JsonPlusSerializer(allowed_msgpack_modules=list(ALLOWED_MSGPACK_MODULES))
        saver = SqliteSaver(conn, serde=serde)
        saver.setup()
        yield saver
    finally:
        conn.close()
