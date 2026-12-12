"""Least-privilege MCP server exposing retrieval and document inspection tools (FR-9 / NFR-5)."""

from __future__ import annotations

from datetime import date
from pathlib import Path
from typing import Any

import httpx
from mcp.server.mcpserver import MCPServer

from rag_assistant.agent.guardrails import (
    sanitize_untrusted_text,
    screen_retrieved_chunks,
    screen_tool_call,
)
from rag_assistant.config import AppSettings, DocType, RetrievalMode
from rag_assistant.health import run_health_check
from rag_assistant.ingest.embedder import OllamaEmbedder
from rag_assistant.ingest.manifest import ManifestStore
from rag_assistant.retrieve import (
    MetadataFilter,
    QdrantRetriever,
    QdrantVectorIndex,
    QueryEmbedder,
)


def _validate_relative_source(source: str, corpus_dir: Path) -> str:
    """Validate that ``source`` is a safe corpus-relative POSIX path."""
    cleaned = source.strip().replace("\\", "/")
    if not cleaned or Path(cleaned).is_absolute():
        raise ValueError(f"Invalid relative source path: '{source}'")
    corpus_root = corpus_dir.resolve()
    resolved = (corpus_root / cleaned).resolve()
    if not resolved.is_relative_to(corpus_root) or resolved == corpus_root:
        raise ValueError(f"Unsafe source path '{source}' outside corpus directory")
    return resolved.relative_to(corpus_root).as_posix()


def create_mcp_server(
    settings: AppSettings,
    *,
    embedder: QueryEmbedder | None = None,
    retriever: QdrantRetriever | None = None,
    http_client: httpx.Client | None = None,
) -> MCPServer:
    """Create an MCPServer exposing read-only retrieval and corpus tools."""
    mcp = MCPServer("rag-assistant")
    resolved_embedder: QueryEmbedder = embedder or OllamaEmbedder(
        settings,
        http_client=http_client,
    )
    resolved_index = QdrantVectorIndex(
        qdrant_path=settings.storage.qdrant_path,
        collection_name=settings.storage.collection_name,
        embedding_dimension=settings.ollama.embedding_dimension,
    )
    resolved_retriever = retriever or QdrantRetriever(
        settings,
        embedder=resolved_embedder,
        vector_index=resolved_index,
    )

    @mcp.tool()
    def search_knowledge_base(
        query: str,
        top_k: int = 5,
        mode: RetrievalMode | None = None,
        source: str | None = None,
        doc_type: DocType | None = None,
        tag: str | None = None,
        date_from: str | None = None,
        date_to: str | None = None,
    ) -> dict[str, Any]:
        """Search the local knowledge base with optional retrieval mode and metadata filters."""
        args_payload = {
            "query": query,
            "top_k": top_k,
            "mode": mode,
            "source": source,
            "doc_type": doc_type,
            "tag": tag,
            "date_from": date_from,
            "date_to": date_to,
        }
        screen_tool_call("search_knowledge_base", args_payload, ())

        metadata_filter = MetadataFilter(
            sources=[_validate_relative_source(source, settings.storage.corpus_dir)]
            if source
            else None,
            doc_types=[doc_type] if doc_type else None,
            tags=[tag] if tag else None,
            date_from=date.fromisoformat(date_from) if date_from else None,
            date_to=date.fromisoformat(date_to) if date_to else None,
        )
        hits = resolved_retriever.retrieve(
            query,
            top_k=top_k,
            mode=mode,
            filters=None if metadata_filter.is_empty() else metadata_filter,
        )
        scan = screen_retrieved_chunks(hits)
        return {
            "query": query,
            "mode": mode or settings.retrieval.mode,
            "injection_flagged": scan.flagged,
            "hits": [
                {
                    "chunk_id": hit.chunk_id,
                    "source": hit.source,
                    "doc_type": hit.doc_type,
                    "page": hit.page,
                    "section": hit.section,
                    "score": hit.score,
                    "doc_date": hit.doc_date.isoformat() if hit.doc_date else None,
                    "tags": hit.tags,
                    "text": sanitize_untrusted_text(hit.text),
                }
                for hit in hits
            ],
        }

    @mcp.tool()
    def list_corpus_documents() -> dict[str, Any]:
        """List indexed documents and metadata recorded in the ingestion manifest."""
        manifest = ManifestStore(
            settings.storage.qdrant_path,
            settings.storage.collection_name,
        ).read()
        documents = [
            {
                "source": entry.relative_path,
                "doc_type": entry.doc_type,
                "chunk_count": len(entry.chunk_ids),
                "parser_used": entry.parser_used,
                "sha256": entry.sha256,
                "updated_at": entry.updated_at.isoformat(),
            }
            for entry in sorted(manifest.entries.values(), key=lambda e: e.relative_path)
        ]
        return {
            "collection_name": manifest.collection_name,
            "document_count": len(documents),
            "documents": documents,
        }

    @mcp.tool()
    def get_document_excerpt(
        source: str,
        chunk_id: str | None = None,
        limit: int = 10,
    ) -> dict[str, Any]:
        """Fetch indexed chunk excerpts for a specific corpus document and optional chunk_id."""
        screen_tool_call(
            "get_document_excerpt",
            {"source": source, "chunk_id": chunk_id, "limit": limit},
            (),
        )
        safe_source = _validate_relative_source(source, settings.storage.corpus_dir)
        chunks = resolved_index.get_chunks(
            source=safe_source,
            chunk_id=chunk_id,
            limit=limit,
        )
        scan = screen_retrieved_chunks(chunks)
        return {
            "source": safe_source,
            "injection_flagged": scan.flagged,
            "chunks": [
                {
                    "chunk_id": chunk.chunk_id,
                    "page": chunk.page,
                    "section": chunk.section,
                    "text": sanitize_untrusted_text(chunk.text),
                }
                for chunk in chunks
            ],
        }

    @mcp.tool()
    def health_status() -> dict[str, Any]:
        """Return startup health status across Ollama, required models, and Qdrant."""
        report = run_health_check(settings, http_client=http_client)
        return report.model_dump(mode="json")

    return mcp
