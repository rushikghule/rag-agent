"""MCP server exposing least-privilege retrieval and document tools."""

from __future__ import annotations

from rag_assistant.mcp_server.server import create_mcp_server

__all__ = ["create_mcp_server"]
