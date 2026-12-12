"""Data models for golden datasets, evaluation metrics, and baselines (FR-12 / FR-25)."""

from __future__ import annotations

from datetime import UTC, datetime

from pydantic import BaseModel, Field

from rag_assistant.config import ProfileName, RetrievalMode
from rag_assistant.retrieve.models import MetadataFilter

EVAL_BASELINE_SCHEMA_VERSION = 1


class GoldenExample(BaseModel):
    """Single golden evaluation item with expected retrieval targets and reference answer."""

    id: str = Field(min_length=1)
    question: str = Field(min_length=1)
    expected_sources: list[str] = Field(default_factory=list)
    expected_chunk_ids: list[str] = Field(default_factory=list)
    reference_answer: str = ""
    should_decline: bool = False
    filters: MetadataFilter | None = None


class GenerationScores(BaseModel):
    """Local LLM-judge generation quality metrics (aligned with Ragas dimensions)."""

    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)


class ExampleEvalResult(BaseModel):
    """Evaluation outcome for a single GoldenExample."""

    id: str
    question: str
    recall_at_k: float
    mrr: float
    declined: bool
    expected_decline: bool
    refusal_correct: bool
    latency_ms: float
    generation: GenerationScores
    retrieved_sources: list[str] = Field(default_factory=list)
    retrieved_chunk_ids: list[str] = Field(default_factory=list)


class EvalSummaryMetrics(BaseModel):
    """Aggregated retrieval, generation, refusal, and latency metrics."""

    recall_at_k: float = Field(ge=0.0, le=1.0)
    mrr: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    refusal_accuracy: float = Field(ge=0.0, le=1.0)
    mean_latency_ms: float = Field(ge=0.0)


class EvalBaseline(BaseModel):
    """Persisted baseline metrics used as the CI regression threshold."""

    schema_version: int = EVAL_BASELINE_SCHEMA_VERSION
    metrics: EvalSummaryMetrics
    tolerance: float = Field(default=0.0, ge=0.0, le=1.0)
    recorded_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class EvalReport(BaseModel):
    """Complete evaluation run report including per-example breakdown and regressions."""

    profile: ProfileName
    retrieval_mode: RetrievalMode
    k: int = Field(ge=1)
    total_examples: int = Field(ge=1)
    metrics: EvalSummaryMetrics
    results: list[ExampleEvalResult] = Field(default_factory=list)
    regressions: list[str] = Field(default_factory=list)
    passed: bool = True
