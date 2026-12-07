"""Foundation layout tests (Spec 00)."""

from __future__ import annotations

import importlib

import rag_assistant


def test_package_layout_importable() -> None:
    """All core subpackages under rag_assistant must import cleanly."""
    assert rag_assistant.__version__ == "0.1.0"

    subpackages = (
        "rag_assistant.config",
        "rag_assistant.ingest",
        "rag_assistant.retrieve",
        "rag_assistant.agent",
        "rag_assistant.mcp_server",
        "rag_assistant.eval",
        "rag_assistant.api",
    )
    for module_name in subpackages:
        module = importlib.import_module(module_name)
        assert module is not None
