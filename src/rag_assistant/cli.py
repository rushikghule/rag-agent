"""Command-line interface for the Local Agentic RAG Knowledge Assistant."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from rag_assistant.agent import (
    ChatGenerationError,
    OllamaChatClient,
    answer_question,
    run_agent,
)
from rag_assistant.config import (
    VALID_PROFILES,
    DocType,
    IndexCompatibilityError,
    ProfileName,
    load_settings,
    reindex_collection,
)
from rag_assistant.health import StartupHealthError, ensure_healthy, run_health_check
from rag_assistant.ingest import EmbeddingError, OllamaEmbedder, sync_corpus
from rag_assistant.retrieve import MetadataFilter, QdrantRetriever


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-assistant",
        description="Local Agentic RAG Knowledge Assistant CLI",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    config_parser = subparsers.add_parser("config", help="Inspect configuration profiles")
    config_sub = config_parser.add_subparsers(dest="config_action", required=True)
    show_parser = config_sub.add_parser("show", help="Print resolved configuration JSON")
    _add_profile_args(show_parser)

    reindex_parser = subparsers.add_parser(
        "reindex",
        help="Rebuild the vector collection and index metadata for the active profile",
    )
    _add_profile_args(reindex_parser)

    health_parser = subparsers.add_parser(
        "health",
        help="Verify Ollama, required model tags, and embedded Qdrant readiness",
    )
    _add_profile_args(health_parser)

    ingest_parser = subparsers.add_parser(
        "ingest",
        help="Incrementally parse, chunk, and embed corpus documents",
    )
    _add_profile_args(ingest_parser)
    ingest_parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip Ollama/Qdrant startup health check before ingesting",
    )

    ask_parser = subparsers.add_parser(
        "ask",
        help="Ask a question using configured retrieval mode with verified citations",
    )
    ask_parser.add_argument("question", help="Question to answer from the indexed corpus")
    _add_profile_args(ask_parser)
    ask_parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip Ollama/Qdrant startup health check before querying",
    )
    ask_parser.add_argument(
        "--source",
        action="append",
        dest="sources",
        default=None,
        help="Filter retrieval by corpus-relative source path (repeatable)",
    )
    ask_parser.add_argument(
        "--doc-type",
        action="append",
        dest="doc_types",
        choices=("pdf", "md", "txt"),
        default=None,
        help="Filter retrieval by document type (repeatable)",
    )
    ask_parser.add_argument(
        "--tag",
        action="append",
        dest="tags",
        default=None,
        help="Filter retrieval by metadata tag (repeatable)",
    )
    ask_parser.add_argument(
        "--date-from",
        type=date.fromisoformat,
        default=None,
        help="Filter documents dated on or after YYYY-MM-DD",
    )
    ask_parser.add_argument(
        "--date-to",
        type=date.fromisoformat,
        default=None,
        help="Filter documents dated on or before YYYY-MM-DD",
    )
    ask_parser.add_argument(
        "--trace",
        action="store_true",
        help="Include LangGraph step-by-step observability trace in JSON output",
    )
    ask_parser.add_argument(
        "--baseline",
        action="store_true",
        help="Use single-shot baseline RAG instead of the LangGraph agent",
    )

    return parser


def _add_profile_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--profile",
        choices=VALID_PROFILES,
        default=None,
        help="Configuration profile (defaults to RAG_PROFILE or 'local')",
    )
    parser.add_argument(
        "--config-dir",
        type=Path,
        default=None,
        help="Optional directory containing <profile>.toml files",
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    profile: ProfileName | None = args.profile
    config_dir: Path | None = args.config_dir

    if args.command == "config" and args.config_action == "show":
        settings = load_settings(profile=profile, config_dir=config_dir)
        print(settings.model_dump_json(indent=2))
        return 0

    if args.command == "reindex":
        settings = load_settings(profile=profile, config_dir=config_dir)
        metadata = reindex_collection(settings)
        payload = {
            "status": "reindexed",
            "profile": settings.profile,
            "qdrant_path": str(settings.storage.qdrant_path),
            "metadata": json.loads(metadata.model_dump_json()),
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "health":
        settings = load_settings(profile=profile, config_dir=config_dir)
        report = run_health_check(settings)
        print(report.model_dump_json(indent=2))
        return 0 if report.status == "healthy" else 1

    if args.command == "ingest":
        settings = load_settings(profile=profile, config_dir=config_dir)
        try:
            if not args.skip_health_check:
                ensure_healthy(settings)
            embedder = OllamaEmbedder(settings)
            report = sync_corpus(settings, embedder=embedder)
        except (StartupHealthError, IndexCompatibilityError, EmbeddingError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        print(report.model_dump_json(indent=2))
        return 0

    if args.command == "ask":
        settings = load_settings(profile=profile, config_dir=config_dir)
        try:
            if not args.skip_health_check:
                ensure_healthy(settings)
            embedder = OllamaEmbedder(settings)
            retriever = QdrantRetriever(settings, embedder=embedder)
            chat_client = OllamaChatClient(settings)
            doc_types: list[DocType] | None = args.doc_types
            metadata_filter = MetadataFilter(
                sources=args.sources,
                doc_types=doc_types,
                date_from=args.date_from,
                date_to=args.date_to,
                tags=args.tags,
            )
            answer_kwargs = {"filters": metadata_filter} if not metadata_filter.is_empty() else {}
            if args.baseline:
                response = answer_question(
                    args.question,
                    settings,
                    retriever=retriever,
                    chat_client=chat_client,
                    **answer_kwargs,
                )
                print(response.model_dump_json(indent=2))
                return 0

            result = run_agent(
                args.question,
                settings,
                retriever=retriever,
                chat_client=chat_client,
                **answer_kwargs,
            )
        except (
            StartupHealthError,
            IndexCompatibilityError,
            EmbeddingError,
            ChatGenerationError,
            ValueError,
        ) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        if args.trace:
            print(result.model_dump_json(indent=2))
        else:
            print(result.response.model_dump_json(indent=2))
        return 0

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
