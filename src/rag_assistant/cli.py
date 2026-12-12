"""Command-line interface for the Local Agentic RAG Knowledge Assistant."""

from __future__ import annotations

import argparse
import json
import sys
import uuid
from collections.abc import Sequence
from datetime import date
from pathlib import Path

from rag_assistant.agent import (
    ChatGenerationError,
    OllamaChatClient,
    PromptInjectionError,
    SensitiveActionRequest,
    answer_question,
    open_sqlite_checkpointer,
    request_sensitive_action,
    resume_sensitive_action,
    run_agent,
)
from rag_assistant.config import (
    VALID_PROFILES,
    AppSettings,
    DocType,
    IndexCompatibilityError,
    IndexMetadataStore,
    ProfileName,
    load_settings,
)
from rag_assistant.eval import (
    EvalBaseline,
    load_baseline,
    load_golden_set,
    run_evaluation,
    save_baseline,
)
from rag_assistant.health import StartupHealthError, ensure_healthy, run_health_check
from rag_assistant.ingest import EmbeddingError, OllamaEmbedder, sync_corpus
from rag_assistant.logging_utils import configure_logging
from rag_assistant.mcp_server import create_mcp_server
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
    reindex_parser.add_argument(
        "--yes",
        action="store_true",
        help="Explicitly approve reindexing without an interactive confirmation prompt",
    )

    delete_parser = subparsers.add_parser(
        "delete-doc",
        help="Delete a corpus document and its vectors after explicit approval",
    )
    delete_parser.add_argument("source", help="Corpus-relative path to delete")
    _add_profile_args(delete_parser)
    delete_parser.add_argument(
        "--yes",
        action="store_true",
        help="Explicitly approve deletion without an interactive confirmation prompt",
    )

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
    ask_parser.add_argument(
        "--thread-id",
        default=None,
        help="Optional conversation thread ID to persist and resume multi-turn state",
    )

    mcp_parser = subparsers.add_parser(
        "mcp",
        help="Run the least-privilege MCP server over stdio transport",
    )
    _add_profile_args(mcp_parser)

    serve_parser = subparsers.add_parser(
        "serve",
        help="Start the FastAPI backend and local web chat UI",
    )
    _add_profile_args(serve_parser)
    serve_parser.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind host (defaults to 127.0.0.1)",
    )
    serve_parser.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Bind port (defaults to 8000)",
    )

    eval_parser = subparsers.add_parser(
        "eval",
        help="Run golden-set evaluation and check metrics against recorded baseline",
    )
    _add_profile_args(eval_parser)
    eval_parser.add_argument(
        "--golden-set",
        type=Path,
        required=True,
        help="Path to golden dataset JSON or JSONL file",
    )
    eval_parser.add_argument(
        "--baseline-file",
        type=Path,
        default=None,
        help="Optional baseline JSON file for regression gating",
    )
    eval_parser.add_argument(
        "--update-baseline",
        action="store_true",
        help="Record evaluated summary metrics as the new baseline JSON",
    )
    eval_parser.add_argument(
        "--skip-health-check",
        action="store_true",
        help="Skip Ollama/Qdrant startup health check before evaluating",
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


def _run_hitl_action(
    request: SensitiveActionRequest,
    settings: AppSettings,
    *,
    auto_approve: bool,
) -> tuple[bool, dict[str, object]]:
    """Pause via LangGraph interrupt() and resume with explicit CLI/interactive approval."""
    thread_id = f"cli-{request.action}-{uuid.uuid4().hex[:8]}"
    with open_sqlite_checkpointer(settings) as checkpointer:
        pending = request_sensitive_action(
            request,
            settings,
            checkpointer=checkpointer,
            thread_id=thread_id,
        )
        if pending.status != "pending_approval":
            return pending.status == "executed", pending.model_dump(mode="json")

        approved = auto_approve
        reason = "Approved via --yes" if auto_approve else ""
        if not auto_approve:
            try:
                answer = input(
                    f"Approve sensitive action '{request.action}' on '{request.target}'? [y/N]: "
                )
                approved = answer.strip().lower() in {"y", "yes"}
                if not approved:
                    reason = "Declined at interactive confirmation prompt"
            except EOFError:
                approved = False
                reason = "No interactive approval received (--yes not provided)"

        outcome = resume_sensitive_action(
            thread_id,
            approved=approved,
            reason=reason,
            settings=settings,
            checkpointer=checkpointer,
        )
        return outcome.status == "executed", outcome.model_dump(mode="json")


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = _build_parser()
    args = parser.parse_args(argv)
    profile: ProfileName | None = args.profile
    config_dir: Path | None = args.config_dir

    if args.command == "config" and args.config_action == "show":
        settings = load_settings(profile=profile, config_dir=config_dir)
        configure_logging(settings.logging.level)
        print(settings.model_dump_json(indent=2))
        return 0

    if args.command == "reindex":
        settings = load_settings(profile=profile, config_dir=config_dir)
        configure_logging(settings.logging.level)
        req = SensitiveActionRequest(
            action="reindex_corpus",
            target=settings.storage.collection_name,
            reason="CLI reindex request",
        )
        try:
            ok, outcome_payload = _run_hitl_action(req, settings, auto_approve=bool(args.yes))
        except (PromptInjectionError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        if not ok:
            print(json.dumps(outcome_payload, indent=2), file=sys.stderr)
            return 1
        metadata = IndexMetadataStore(
            settings.storage.qdrant_path,
            settings.storage.collection_name,
        ).read()
        payload = {
            "status": "reindexed",
            "profile": settings.profile,
            "qdrant_path": str(settings.storage.qdrant_path),
            "metadata": json.loads(metadata.model_dump_json()) if metadata else None,
            "outcome": outcome_payload,
        }
        print(json.dumps(payload, indent=2))
        return 0

    if args.command == "delete-doc":
        settings = load_settings(profile=profile, config_dir=config_dir)
        req = SensitiveActionRequest(
            action="delete_document",
            target=args.source,
            reason="CLI delete-doc request",
        )
        try:
            ok, outcome_payload = _run_hitl_action(req, settings, auto_approve=bool(args.yes))
        except (PromptInjectionError, ValueError) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        print(json.dumps(outcome_payload, indent=2), file=sys.stdout if ok else sys.stderr)
        return 0 if ok else 1

    if args.command == "health":
        settings = load_settings(profile=profile, config_dir=config_dir)
        report = run_health_check(settings)
        print(report.model_dump_json(indent=2))
        return 0 if report.status == "healthy" else 1

    if args.command == "ingest":
        settings = load_settings(profile=profile, config_dir=config_dir)
        configure_logging(settings.logging.level)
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
        configure_logging(settings.logging.level)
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

            if args.thread_id:
                with open_sqlite_checkpointer(settings) as checkpointer:
                    result = run_agent(
                        args.question,
                        settings,
                        retriever=retriever,
                        chat_client=chat_client,
                        checkpointer=checkpointer,
                        thread_id=args.thread_id,
                        **answer_kwargs,
                    )
            else:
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

    if args.command == "mcp":
        settings = load_settings(profile=profile, config_dir=config_dir)
        server = create_mcp_server(settings)
        server.run(transport="stdio")
        return 0

    if args.command == "serve":
        import uvicorn

        from rag_assistant.api import create_app

        settings = load_settings(profile=profile, config_dir=config_dir)
        configure_logging(settings.logging.level)
        app = create_app(settings)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    if args.command == "eval":
        settings = load_settings(profile=profile or "eval", config_dir=config_dir)
        try:
            if not args.skip_health_check:
                ensure_healthy(settings)
            examples = load_golden_set(args.golden_set)
            baseline = (
                None
                if args.update_baseline or args.baseline_file is None
                else load_baseline(args.baseline_file)
            )
            embedder = OllamaEmbedder(settings)
            retriever = QdrantRetriever(settings, embedder=embedder)
            chat_client = OllamaChatClient(settings)
            report = run_evaluation(
                settings,
                examples,
                retriever=retriever,
                chat_client=chat_client,
                baseline=baseline,
            )
            if args.update_baseline and args.baseline_file is not None:
                save_baseline(args.baseline_file, EvalBaseline(metrics=report.metrics))
        except (
            StartupHealthError,
            IndexCompatibilityError,
            EmbeddingError,
            ChatGenerationError,
            FileNotFoundError,
            ValueError,
        ) as exc:
            print(json.dumps({"error": str(exc)}, indent=2), file=sys.stderr)
            return 1
        print(report.model_dump_json(indent=2))
        return 0 if report.passed else 1

    parser.error(f"Unsupported command: {args.command}")
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
