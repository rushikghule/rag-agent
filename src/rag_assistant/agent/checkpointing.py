"""Persistent SQLite checkpointing helpers for LangGraph sessions (FR-11)."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from langgraph.checkpoint.sqlite import SqliteSaver

from rag_assistant.config import AppSettings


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
        saver = SqliteSaver(conn)
        saver.setup()
        yield saver
    finally:
        conn.close()
