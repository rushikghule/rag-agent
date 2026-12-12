"""Deterministic tests for FR-12 & FR-25 evaluation suite and regression gating."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import pytest

from rag_assistant.agent import (
    ChatMessage,
    Citation,
    GradeResult,
    RagResponse,
    RouteDecision,
    VerificationResult,
)
from rag_assistant.config import AppSettings, load_settings
from rag_assistant.eval import (
    EvalBaseline,
    EvalSummaryMetrics,
    GenerationScores,
    GoldenExample,
    OllamaJudgeEvaluator,
    compare_against_baseline,
    compute_mrr,
    compute_recall_at_k,
    load_baseline,
    load_golden_set,
    run_evaluation,
    save_baseline,
)
from rag_assistant.ingest import sync_corpus
from rag_assistant.retrieve import QdrantRetriever


class _EvalEmbedder:
    model_name = "qwen3-embedding:0.6b"
    dimension = 4

    def _encode(self, text: str) -> list[float]:
        if "qdrant" in text.lower():
            return [1.0, 0.0, 0.0, 0.0]
        return [0.0, 1.0, 0.0, 0.0]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        return [self._encode(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._encode(text)


class _ScriptedEvalChat:
    def __init__(self, outputs: Sequence[str]) -> None:
        self._outputs = list(outputs)
        self.calls: list[list[ChatMessage]] = []

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        self.calls.append(list(messages))
        idx = min(len(self.calls) - 1, len(self._outputs) - 1)
        return self._outputs[idx]


def _settings(tmp_path: Path) -> AppSettings:
    return load_settings(
        profile="eval",
        ollama={"embedding_dimension": 4},
        retrieval={"mode": "hybrid", "candidate_k": 5, "top_k": 3, "score_threshold": 0.0},
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "eval_kb",
        },
    )


def test_retrieval_metric_functions() -> None:
    """compute_recall_at_k and compute_mrr handle hits, misses, and empty expectations."""
    assert compute_recall_at_k(["a", "b", "c"], ["b", "d"], k=2) == 0.5
    assert compute_recall_at_k(["a", "b", "c"], ["b", "d"], k=1) == 0.0
    assert compute_recall_at_k(["a"], [], k=3) == 1.0

    assert compute_mrr(["x", "b", "c"], ["b", "c"]) == 0.5
    assert compute_mrr(["x", "y"], ["b"]) == 0.0
    assert compute_mrr([], []) == 1.0

    with pytest.raises(ValueError, match="k must be >= 1"):
        compute_recall_at_k(["a"], ["a"], k=0)


def test_ollama_judge_evaluator_modes() -> None:
    """Judge evaluates grounded answers, negative refusals, and malformed fallback."""
    pos_ex = GoldenExample(
        id="q1",
        question="What does Qdrant do?",
        expected_sources=["arch.md"],
        reference_answer="Qdrant performs hybrid search.",
    )
    neg_ex = GoldenExample(
        id="q2",
        question="What is the live stock price?",
        should_decline=True,
    )

    chat = _ScriptedEvalChat(
        [
            GenerationScores(
                faithfulness=1.0,
                answer_relevancy=0.95,
                context_precision=1.0,
                context_recall=0.9,
            ).model_dump_json(),
            "not valid json",
        ]
    )
    judge = OllamaJudgeEvaluator(chat)

    pos_scores = judge.evaluate(
        pos_ex,
        "Qdrant performs hybrid search.",
        ["Qdrant performs hybrid search."],
        declined=False,
    )
    assert pos_scores.faithfulness == 1.0
    assert pos_scores.answer_relevancy == 0.95

    neg_ok = judge.evaluate(neg_ex, "Out of scope.", [], declined=True)
    assert neg_ok.faithfulness == 1.0
    neg_bad = judge.evaluate(neg_ex, "It is $100.", [], declined=False)
    assert neg_bad.faithfulness == 0.0

    malformed_scores = judge.evaluate(pos_ex, "Answer", ["Ctx"], declined=False)
    assert malformed_scores.faithfulness == 0.0


def test_run_evaluation_and_baseline_regression_gate(tmp_path: Path) -> None:
    """End-to-end eval computes metrics + latency and fails CI when metrics regress."""
    settings = _settings(tmp_path)
    corpus = settings.storage.corpus_dir
    corpus.mkdir(parents=True)
    (corpus / "arch.md").write_text(
        "# Architecture\nQdrant runs embedded hybrid RRF search.",
        encoding="utf-8",
    )
    embedder = _EvalEmbedder()
    sync_corpus(settings, embedder=embedder)
    retriever = QdrantRetriever(settings, embedder=embedder)

    golden_path = tmp_path / "golden.jsonl"
    examples = [
        GoldenExample(
            id="g1",
            question="How does Qdrant run?",
            expected_sources=["arch.md"],
            reference_answer="Qdrant runs embedded hybrid RRF search.",
        ),
        GoldenExample(
            id="g2",
            question="What is today's weather?",
            should_decline=True,
        ),
    ]
    golden_path.write_text("\n".join(ex.model_dump_json() for ex in examples), encoding="utf-8")
    loaded = load_golden_set(golden_path)
    assert len(loaded) == 2

    chat = _ScriptedEvalChat(
        [
            # g1: route -> grade -> generate -> verify -> judge
            RouteDecision(
                route="single_retrieval",
                reason="docs",
                sub_queries=["How does Qdrant run?"],
            ).model_dump_json(),
            GradeResult(
                relevant=True,
                relevant_chunk_ids=["arch.md#c0000"],
                reason="relevant",
            ).model_dump_json(),
            RagResponse(
                answer="Qdrant runs embedded hybrid RRF search.",
                citations=[
                    Citation(
                        document="arch.md",
                        chunk_id="arch.md#c0000",
                        supporting_excerpt="Qdrant runs embedded hybrid RRF search.",
                    )
                ],
            ).model_dump_json(),
            VerificationResult(supported=True, reason="ok").model_dump_json(),
            GenerationScores(
                faithfulness=1.0,
                answer_relevancy=1.0,
                context_precision=1.0,
                context_recall=1.0,
            ).model_dump_json(),
            # g2: out_of_scope
            RouteDecision(route="out_of_scope", reason="live weather").model_dump_json(),
        ]
    )

    report = run_evaluation(
        settings,
        loaded,
        retriever=retriever,
        chat_client=chat,
    )

    assert report.passed is True
    assert report.total_examples == 2
    assert report.metrics.recall_at_k == 1.0
    assert report.metrics.mrr == 1.0
    assert report.metrics.faithfulness == 1.0
    assert report.metrics.refusal_accuracy == 1.0
    assert report.metrics.mean_latency_ms >= 0.0

    # Save baseline and verify passing comparison.
    baseline_path = tmp_path / "baseline.json"
    save_baseline(baseline_path, EvalBaseline(metrics=report.metrics))
    loaded_baseline = load_baseline(baseline_path)
    assert loaded_baseline is not None
    assert compare_against_baseline(report.metrics, loaded_baseline) == []

    # Simulate regression -> compare_against_baseline detects drop.
    regressed = EvalSummaryMetrics(
        recall_at_k=0.5,
        mrr=0.5,
        faithfulness=0.7,
        answer_relevancy=1.0,
        context_precision=1.0,
        context_recall=1.0,
        refusal_accuracy=1.0,
        mean_latency_ms=10.0,
    )
    regressions = compare_against_baseline(regressed, loaded_baseline)
    assert len(regressions) == 3
    assert any("recall_at_k" in msg for msg in regressions)
    assert any("faithfulness" in msg for msg in regressions)

    # Confirm baseline JSON on disk parses cleanly.
    assert json.loads(baseline_path.read_text(encoding="utf-8"))["metrics"]["mrr"] == 1.0
