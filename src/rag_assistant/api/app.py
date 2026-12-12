"""FastAPI backend with SSE streaming chat, clickable citations, and corpus API."""

from __future__ import annotations

import json
import logging
import queue
import threading
import uuid
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import quote

import httpx
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from rag_assistant.agent import (
    AgentTraceStep,
    ChatClient,
    ChatMessage,
    OllamaChatClient,
    PromptInjectionError,
    RagResponse,
    RouteKind,
    SensitiveActionOutcome,
    SensitiveActionRequest,
    open_sqlite_checkpointer,
    request_sensitive_action,
    resume_sensitive_action,
    run_agent,
)
from rag_assistant.config import AppSettings, DocType, IndexCompatibilityError
from rag_assistant.eval import AnswerRating, FeedbackStore, GoldenExample, RatingThumb
from rag_assistant.health import run_health_check
from rag_assistant.ingest import (
    DocumentMetaSidecar,
    ManifestStore,
    OllamaEmbedder,
    SyncReport,
    compute_document_fingerprint,
    detect_doc_type,
    load_document_sidecar,
    scan_supported_files,
    sync_corpus,
    validate_relative_corpus_path,
)
from rag_assistant.ingest.sync import DenseEmbedder
from rag_assistant.logging_utils import configure_logging
from rag_assistant.retrieve import (
    MetadataFilter,
    QdrantRetriever,
    QdrantVectorIndex,
    QueryRetriever,
    RetrievedChunk,
)

logger = logging.getLogger(__name__)

_STATIC_HTML_PATH = Path(__file__).resolve().parent / "static" / "index.html"


class ChatRequest(BaseModel):
    """Chat API request payload."""

    question: str = Field(min_length=1)
    thread_id: str | None = None
    filters: MetadataFilter | None = None
    include_trace: bool = False


class ChatApiResponse(BaseModel):
    """Chat API response payload."""

    thread_id: str
    response: RagResponse
    route: RouteKind | None = None
    retry_count: int = 0
    tokens_used: int = 0
    total_elapsed_ms: float = 0.0
    trace: list[AgentTraceStep] = Field(default_factory=list)


class CorpusDocumentStatus(BaseModel):
    """Index status summary for a single corpus file."""

    source: str
    status: Literal["indexed", "pending_ingest", "stale"]
    doc_type: DocType | None = None
    chunk_count: int = 0
    sha256: str | None = None
    doc_date: str | None = None
    tags: list[str] = Field(default_factory=list)
    parser_used: str | None = None


class CorpusListResponse(BaseModel):
    """Corpus inventory and indexing status response."""

    collection_name: str
    document_count: int
    total_chunks_indexed: int
    documents: list[CorpusDocumentStatus] = Field(default_factory=list)


class ApprovalDecisionRequest(BaseModel):
    """Human-in-the-loop approval decision payload."""

    approved: bool
    reason: str = ""


class CreateRatingRequest(BaseModel):
    """User rating and comment submission payload (FR-26)."""

    thread_id: str | None = None
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    rating: RatingThumb
    score: int | None = Field(default=None, ge=1, le=5)
    comment: str = ""
    declined: bool = False
    cited_sources: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)


class PromoteRatingRequest(BaseModel):
    """Request to promote a stored rating into a golden evaluation file."""

    golden_set_path: str | None = None
    reference_answer: str | None = None


def _sse_event(event_name: str, payload: Any) -> str:
    serialized = payload if isinstance(payload, str) else json.dumps(payload)
    return f"event: {event_name}\ndata: {serialized}\n\n"


def _stream_word_chunks(text: str, words_per_chunk: int = 4) -> Iterator[str]:
    if not text:
        return
    tokens = text.split(" ")
    for idx in range(0, len(tokens), words_per_chunk):
        piece = " ".join(tokens[idx : idx + words_per_chunk])
        if idx + words_per_chunk < len(tokens):
            piece += " "
        yield piece


def create_app(
    settings: AppSettings,
    *,
    embedder: DenseEmbedder | None = None,
    retriever: QueryRetriever | None = None,
    chat_client: ChatClient | None = None,
    http_client: httpx.Client | None = None,
) -> FastAPI:
    """Create the FastAPI application wired to local RAG components."""
    configure_logging(settings.logging.level)

    def _warm_models() -> None:
        """Best-effort: load generator and embedding models so the first query is fast."""
        try:
            _get_embedder().embed_query("warm-up")
            _get_chat_client().chat([ChatMessage(role="user", content="ok")])
            logger.info("warm_up complete")
        except Exception as exc:
            logger.warning("warm_up skipped: %s", exc)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if settings.ollama.warm_on_startup and chat_client is None and embedder is None:
            threading.Thread(target=_warm_models, name="model-warmup", daemon=True).start()
        yield

    app = FastAPI(
        title="Local Agentic RAG Knowledge Assistant",
        version="0.1.0",
        lifespan=_lifespan,
    )

    def _get_embedder() -> DenseEmbedder:
        return embedder or OllamaEmbedder(settings, http_client=http_client)

    def _get_vector_index() -> QdrantVectorIndex:
        return QdrantVectorIndex(
            qdrant_path=settings.storage.qdrant_path,
            collection_name=settings.storage.collection_name,
            embedding_dimension=settings.ollama.embedding_dimension,
        )

    def _get_retriever() -> QueryRetriever:
        if retriever is not None:
            return retriever
        resolved_embedder = _get_embedder()
        return QdrantRetriever(
            settings,
            embedder=resolved_embedder,  # type: ignore[arg-type]
            vector_index=_get_vector_index(),
        )

    def _get_chat_client() -> ChatClient:
        return chat_client or OllamaChatClient(settings, http_client=http_client)

    @app.get("/", response_class=HTMLResponse)
    def ui_index() -> HTMLResponse:
        return HTMLResponse(_STATIC_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> Response:
        return Response(status_code=204)

    @app.get("/health")
    def health() -> JSONResponse:
        report = run_health_check(settings, http_client=http_client)
        status_code = 200 if report.status == "healthy" else 503
        return JSONResponse(status_code=status_code, content=report.model_dump(mode="json"))

    def _execute_chat(
        payload: ChatRequest,
        *,
        on_step: Callable[[AgentTraceStep], None] | None = None,
    ) -> ChatApiResponse:
        if not payload.question.strip():
            raise HTTPException(status_code=400, detail="Question must not be empty")
        thread_id = (payload.thread_id or "").strip() or f"api-{uuid.uuid4().hex[:10]}"
        with open_sqlite_checkpointer(settings) as checkpointer:
            result = run_agent(
                payload.question,
                settings,
                retriever=_get_retriever(),
                chat_client=_get_chat_client(),
                filters=payload.filters
                if payload.filters and not payload.filters.is_empty()
                else None,
                checkpointer=checkpointer,
                thread_id=thread_id,
                on_step=on_step,
            )
        return ChatApiResponse(
            thread_id=thread_id,
            response=result.response,
            route=result.route,
            retry_count=result.retry_count,
            tokens_used=result.tokens_used,
            total_elapsed_ms=result.total_elapsed_ms,
            trace=result.trace if payload.include_trace else [],
        )

    @app.post("/api/chat", response_model=ChatApiResponse)
    def chat(payload: ChatRequest) -> ChatApiResponse:
        return _execute_chat(payload)

    @app.post("/api/chat/stream")
    def chat_stream(payload: ChatRequest) -> StreamingResponse:
        if not payload.question.strip():
            raise HTTPException(status_code=400, detail="Question must not be empty")

        def event_stream() -> Iterator[str]:
            thread_id = (payload.thread_id or "").strip() or f"api-{uuid.uuid4().hex[:10]}"
            yield _sse_event("status", {"stage": "running_agent", "thread_id": thread_id})
            event_queue: queue.Queue[tuple[str, Any]] = queue.Queue()

            def _worker() -> None:
                try:
                    resp = _execute_chat(
                        payload.model_copy(update={"thread_id": thread_id}),
                        on_step=lambda step: event_queue.put(
                            ("step", step.model_dump(mode="json"))
                        ),
                    )
                    event_queue.put(("result", resp))
                except Exception as exc:
                    event_queue.put(("error", str(exc)))

            worker = threading.Thread(target=_worker, daemon=True)
            worker.start()

            api_resp: ChatApiResponse | None = None
            while True:
                kind, data = event_queue.get()
                if kind == "step":
                    yield _sse_event("step", data)
                elif kind == "error":
                    yield _sse_event("error", {"error": data, "thread_id": thread_id})
                    return
                elif kind == "result":
                    api_resp = data
                    break

            worker.join(timeout=1.0)
            assert api_resp is not None
            for delta in _stream_word_chunks(api_resp.response.answer):
                yield _sse_event("token", {"delta": delta})
            for citation in api_resp.response.citations:
                cite_payload = citation.model_dump(mode="json")
                cite_payload["chunk_url"] = (
                    f"/api/corpus/chunks/{quote(citation.chunk_id, safe='')}"
                )
                yield _sse_event("citation", cite_payload)
            yield _sse_event("done", api_resp.model_dump(mode="json"))

        return StreamingResponse(event_stream(), media_type="text/event-stream")

    @app.get("/api/corpus", response_model=CorpusListResponse)
    def list_corpus() -> CorpusListResponse:
        corpus_dir = settings.storage.corpus_dir
        manifest = ManifestStore(
            settings.storage.qdrant_path,
            settings.storage.collection_name,
        ).read()
        files = scan_supported_files(corpus_dir)
        documents: list[CorpusDocumentStatus] = []

        for file_path in files:
            rel_path = file_path.relative_to(corpus_dir).as_posix()
            fingerprint = compute_document_fingerprint(file_path)
            doc_date, tags = load_document_sidecar(file_path)
            entry = manifest.entries.get(rel_path)
            if entry is None:
                status: Literal["indexed", "pending_ingest", "stale"] = "pending_ingest"
                chunk_count = 0
                parser_used = None
            elif entry.sha256 != fingerprint:
                status = "stale"
                chunk_count = len(entry.chunk_ids)
                parser_used = entry.parser_used
            else:
                status = "indexed"
                chunk_count = len(entry.chunk_ids)
                parser_used = entry.parser_used

            documents.append(
                CorpusDocumentStatus(
                    source=rel_path,
                    status=status,
                    doc_type=detect_doc_type(file_path),
                    chunk_count=chunk_count,
                    sha256=fingerprint,
                    doc_date=doc_date.isoformat(),
                    tags=tags,
                    parser_used=parser_used,
                )
            )

        return CorpusListResponse(
            collection_name=settings.storage.collection_name,
            document_count=len(documents),
            total_chunks_indexed=_get_vector_index().count(),
            documents=documents,
        )

    @app.post("/api/corpus/upload", status_code=201, response_model=SyncReport)
    async def upload_document(
        file: Annotated[UploadFile, File(...)],
        tags: Annotated[str, Form()] = "",
        doc_date: Annotated[str | None, Form()] = None,
    ) -> SyncReport:
        filename = file.filename or ""
        try:
            rel_path = validate_relative_corpus_path(filename, settings.storage.corpus_dir)
            detect_doc_type(Path(rel_path))
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        parsed_date: date | None = None
        if doc_date and doc_date.strip():
            try:
                parsed_date = date.fromisoformat(doc_date.strip())
            except ValueError as exc:
                raise HTTPException(status_code=400, detail=f"Invalid doc_date: {exc}") from exc

        clean_tags = [t.strip() for t in tags.split(",") if t.strip()]
        dest = (settings.storage.corpus_dir / rel_path).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        content = await file.read()
        dest.write_bytes(content)

        if parsed_date is not None or clean_tags:
            sidecar = DocumentMetaSidecar(date=parsed_date, tags=clean_tags)
            Path(f"{dest}.meta.json").write_text(
                sidecar.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )

        try:
            return sync_corpus(
                settings,
                embedder=_get_embedder(),
                vector_index=_get_vector_index(),
            )
        except IndexCompatibilityError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/corpus/chunks/{chunk_id:path}", response_model=RetrievedChunk)
    def get_chunk(chunk_id: str) -> RetrievedChunk:
        chunks = _get_vector_index().get_chunks(chunk_id=chunk_id, limit=1)
        if not chunks:
            raise HTTPException(status_code=404, detail=f"Chunk '{chunk_id}' not found")
        return chunks[0]

    @app.delete("/api/corpus/{source:path}", status_code=202, response_model=SensitiveActionOutcome)
    def request_delete_document(source: str) -> SensitiveActionOutcome:
        try:
            safe_source = validate_relative_corpus_path(source, settings.storage.corpus_dir)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        thread_id = f"hitl-del-{uuid.uuid4().hex[:8]}"
        try:
            with open_sqlite_checkpointer(settings) as checkpointer:
                return request_sensitive_action(
                    SensitiveActionRequest(
                        action="delete_document",
                        target=safe_source,
                        reason="API delete request",
                    ),
                    settings,
                    checkpointer=checkpointer,
                    thread_id=thread_id,
                )
        except PromptInjectionError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/reindex", status_code=202, response_model=SensitiveActionOutcome)
    def request_reindex() -> SensitiveActionOutcome:
        thread_id = f"hitl-reindex-{uuid.uuid4().hex[:8]}"
        with open_sqlite_checkpointer(settings) as checkpointer:
            return request_sensitive_action(
                SensitiveActionRequest(
                    action="reindex_corpus",
                    target=settings.storage.collection_name,
                    reason="API reindex request",
                ),
                settings,
                checkpointer=checkpointer,
                thread_id=thread_id,
            )

    @app.post("/api/approvals/{thread_id}", response_model=SensitiveActionOutcome)
    def resolve_approval(
        thread_id: str,
        decision: ApprovalDecisionRequest,
    ) -> SensitiveActionOutcome:
        with open_sqlite_checkpointer(settings) as checkpointer:
            return resume_sensitive_action(
                thread_id,
                approved=decision.approved,
                reason=decision.reason,
                settings=settings,
                checkpointer=checkpointer,
            )

    def _feedback_store() -> FeedbackStore:
        return FeedbackStore(
            settings.storage.qdrant_path,
            settings.storage.collection_name,
        )

    @app.post("/api/ratings", status_code=201, response_model=AnswerRating)
    def create_rating(payload: CreateRatingRequest) -> AnswerRating:
        resolved_score = (
            payload.score if payload.score is not None else (5 if payload.rating == "up" else 1)
        )
        rating = AnswerRating(
            thread_id=payload.thread_id,
            question=payload.question,
            answer=payload.answer,
            rating=payload.rating,
            score=resolved_score,
            comment=payload.comment,
            declined=payload.declined,
            cited_sources=payload.cited_sources,
            cited_chunk_ids=payload.cited_chunk_ids,
            trace=payload.trace,
        )
        return _feedback_store().add(rating)

    @app.get("/api/ratings", response_model=list[AnswerRating])
    def list_ratings() -> list[AnswerRating]:
        return _feedback_store().list_all()

    @app.post("/api/ratings/{rating_id}/promote", response_model=GoldenExample)
    def promote_rating(
        rating_id: str,
        payload: PromoteRatingRequest | None = None,
    ) -> GoldenExample:
        body = payload or PromoteRatingRequest()
        base_dir = settings.storage.qdrant_path.resolve()
        if body.golden_set_path:
            rel_golden = validate_relative_corpus_path(body.golden_set_path, base_dir)
            golden_path = (base_dir / rel_golden).resolve()
        else:
            golden_path = (base_dir / "promoted_golden_set.json").resolve()

        try:
            return _feedback_store().promote_to_golden_set(
                rating_id,
                golden_path,
                reference_answer=body.reference_answer,
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    return app
