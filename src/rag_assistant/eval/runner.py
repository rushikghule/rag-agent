"""Golden-set evaluation runner and baseline regression gate (FR-12 / FR-25)."""

from __future__ import annotations

import json
import os
import time
from collections.abc import Sequence
from pathlib import Path

from rag_assistant.agent import ChatClient, run_agent
from rag_assistant.config import AppSettings
from rag_assistant.eval.metrics import (
    JudgeEvaluator,
    OllamaJudgeEvaluator,
    compute_mrr,
    compute_recall_at_k,
)
from rag_assistant.eval.models import (
    EvalBaseline,
    EvalReport,
    EvalSummaryMetrics,
    ExampleEvalResult,
    GoldenExample,
)
from rag_assistant.retrieve import MetadataFilter, RetrievedChunk
from rag_assistant.retrieve.retriever import QueryRetriever

GATED_METRIC_NAMES: tuple[str, ...] = (
    "recall_at_k",
    "mrr",
    "faithfulness",
    "answer_relevancy",
    "context_precision",
    "context_recall",
    "refusal_accuracy",
)


def load_golden_set(path: Path) -> list[GoldenExample]:
    """Load golden evaluation examples from a JSON array or JSONL file."""
    if not path.is_file():
        raise FileNotFoundError(f"Golden set file not found: {path}")
    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        raise ValueError(f"Golden set file is empty: {path}")

    if raw_text.startswith("["):
        items = json.loads(raw_text)
        examples = [GoldenExample.model_validate(item) for item in items]
    else:
        examples = [
            GoldenExample.model_validate_json(line)
            for line in raw_text.splitlines()
            if line.strip()
        ]
    if not examples:
        raise ValueError(f"Golden set contains zero examples: {path}")
    return examples


def load_baseline(path: Path) -> EvalBaseline | None:
    """Load persisted baseline JSON, or return None if absent."""
    if not path.is_file():
        return None
    return EvalBaseline.model_validate_json(path.read_text(encoding="utf-8"))


def save_baseline(path: Path, baseline: EvalBaseline) -> Path:
    """Atomically write EvalBaseline JSON to disk."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(".json.tmp")
    tmp_path.write_text(baseline.model_dump_json(indent=2) + "\n", encoding="utf-8")
    os.replace(tmp_path, path)
    return path


def compare_against_baseline(
    metrics: EvalSummaryMetrics,
    baseline: EvalBaseline,
) -> list[str]:
    """Return human-readable regression errors for any metric dropping below baseline."""
    regressions: list[str] = []
    tol = baseline.tolerance
    for name in GATED_METRIC_NAMES:
        current = float(getattr(metrics, name))
        floor = float(getattr(baseline.metrics, name)) - tol
        if current < floor:
            regressions.append(
                f"{name}={current:.4f} dropped below baseline {getattr(baseline.metrics, name):.4f}"
                + (f" (tolerance={tol:.4f})" if tol > 0.0 else "")
            )
    return regressions


class _RecordingRetriever:
    """Wrapper capturing retrieved chunks during agent execution for retrieval metrics."""

    def __init__(self, inner: QueryRetriever) -> None:
        self._inner = inner
        self.captured: list[RetrievedChunk] = []

    def reset(self) -> None:
        self.captured.clear()

    def retrieve(
        self,
        query: str,
        *,
        top_k: int | None = None,
        score_threshold: float | None = None,
        filters: MetadataFilter | None = None,
    ) -> list[RetrievedChunk]:
        hits = (
            self._inner.retrieve(
                query,
                top_k=top_k,
                score_threshold=score_threshold,
                filters=filters,
            )
            if filters is not None
            else self._inner.retrieve(
                query,
                top_k=top_k,
                score_threshold=score_threshold,
            )
        )
        self.captured.extend(hits)
        return hits


def run_evaluation(
    settings: AppSettings,
    examples: Sequence[GoldenExample],
    *,
    retriever: QueryRetriever,
    chat_client: ChatClient,
    judge: JudgeEvaluator | None = None,
    baseline: EvalBaseline | None = None,
    k: int | None = None,
) -> EvalReport:
    """Execute the full evaluation suite and gate against optional baseline."""
    if not examples:
        raise ValueError("examples must not be empty")

    resolved_k = k if k is not None else settings.retrieval.top_k
    if resolved_k < 1:
        raise ValueError("k must be >= 1")

    resolved_judge: JudgeEvaluator = judge or OllamaJudgeEvaluator(chat_client)
    recording_retriever = _RecordingRetriever(retriever)
    results: list[ExampleEvalResult] = []

    for example in examples:
        recording_retriever.reset()
        t0 = time.monotonic()
        agent_res = run_agent(
            example.question,
            settings,
            retriever=recording_retriever,
            chat_client=chat_client,
            filters=example.filters,
        )
        latency_ms = round((time.monotonic() - t0) * 1000.0, 2)

        deduped_chunks: dict[str, RetrievedChunk] = {}
        for chunk in recording_retriever.captured:
            prev = deduped_chunks.get(chunk.chunk_id)
            if prev is None or chunk.score > prev.score:
                deduped_chunks[chunk.chunk_id] = chunk
        ordered_chunks = sorted(
            deduped_chunks.values(),
            key=lambda c: c.score,
            reverse=True,
        )

        retrieved_ids = [c.chunk_id for c in ordered_chunks]
        retrieved_sources = list(dict.fromkeys(c.source for c in ordered_chunks))

        if example.expected_chunk_ids:
            recall = compute_recall_at_k(retrieved_ids, example.expected_chunk_ids, resolved_k)
            mrr = compute_mrr(retrieved_ids, example.expected_chunk_ids)
        else:
            recall = compute_recall_at_k(retrieved_sources, example.expected_sources, resolved_k)
            mrr = compute_mrr(retrieved_sources, example.expected_sources)

        declined = agent_res.response.declined
        refusal_correct = declined == example.should_decline
        gen_scores = resolved_judge.evaluate(
            example,
            agent_res.response.answer,
            [c.text for c in ordered_chunks[:resolved_k]],
            declined=declined,
        )

        results.append(
            ExampleEvalResult(
                id=example.id,
                question=example.question,
                recall_at_k=recall,
                mrr=mrr,
                declined=declined,
                expected_decline=example.should_decline,
                refusal_correct=refusal_correct,
                latency_ms=latency_ms,
                generation=gen_scores,
                retrieved_sources=retrieved_sources,
                retrieved_chunk_ids=retrieved_ids,
            )
        )

    n = len(results)
    summary = EvalSummaryMetrics(
        recall_at_k=round(sum(r.recall_at_k for r in results) / n, 6),
        mrr=round(sum(r.mrr for r in results) / n, 6),
        faithfulness=round(sum(r.generation.faithfulness for r in results) / n, 6),
        answer_relevancy=round(sum(r.generation.answer_relevancy for r in results) / n, 6),
        context_precision=round(sum(r.generation.context_precision for r in results) / n, 6),
        context_recall=round(sum(r.generation.context_recall for r in results) / n, 6),
        refusal_accuracy=round(sum(1.0 for r in results if r.refusal_correct) / n, 6),
        mean_latency_ms=round(sum(r.latency_ms for r in results) / n, 2),
    )

    regressions = compare_against_baseline(summary, baseline) if baseline is not None else []
    return EvalReport(
        profile=settings.profile,
        retrieval_mode=settings.retrieval.mode,
        k=resolved_k,
        total_examples=n,
        metrics=summary,
        results=results,
        regressions=regressions,
        passed=not regressions,
    )
