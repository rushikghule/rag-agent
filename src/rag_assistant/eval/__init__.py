"""Golden-set evaluation harness, feedback store, and regression reporting."""

from __future__ import annotations

from rag_assistant.eval.feedback import AnswerRating, FeedbackStore, RatingThumb
from rag_assistant.eval.metrics import (
    JudgeEvaluator,
    OllamaJudgeEvaluator,
    compute_mrr,
    compute_recall_at_k,
)
from rag_assistant.eval.models import (
    EVAL_BASELINE_SCHEMA_VERSION,
    EvalBaseline,
    EvalReport,
    EvalSummaryMetrics,
    ExampleEvalResult,
    GenerationScores,
    GoldenExample,
)
from rag_assistant.eval.runner import (
    GATED_METRIC_NAMES,
    compare_against_baseline,
    load_baseline,
    load_golden_set,
    run_evaluation,
    save_baseline,
)

__all__ = [
    "EVAL_BASELINE_SCHEMA_VERSION",
    "GATED_METRIC_NAMES",
    "AnswerRating",
    "EvalBaseline",
    "EvalReport",
    "EvalSummaryMetrics",
    "ExampleEvalResult",
    "FeedbackStore",
    "GenerationScores",
    "GoldenExample",
    "JudgeEvaluator",
    "OllamaJudgeEvaluator",
    "RatingThumb",
    "compare_against_baseline",
    "compute_mrr",
    "compute_recall_at_k",
    "load_baseline",
    "load_golden_set",
    "run_evaluation",
    "save_baseline",
]
