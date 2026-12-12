"""Deterministic retrieval metrics and local Ollama judge evaluator (FR-25)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import ValidationError

from rag_assistant.agent.ollama_chat import ChatClient, ChatMessage
from rag_assistant.eval.models import GenerationScores, GoldenExample


class JudgeEvaluator(Protocol):
    """Protocol for evaluating generation faithfulness, relevancy, precision, and recall."""

    def evaluate(
        self,
        example: GoldenExample,
        answer: str,
        contexts: Sequence[str],
        *,
        declined: bool,
    ) -> GenerationScores:
        """Return bounded [0.0, 1.0] generation scores for a single QA result."""
        ...


def compute_recall_at_k(
    retrieved: Sequence[str],
    expected: Sequence[str],
    k: int,
) -> float:
    """Compute recall@k over unique expected identifiers."""
    if k < 1:
        raise ValueError("k must be >= 1")
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    top_k_set = set(list(dict.fromkeys(retrieved))[:k])
    return round(len(top_k_set & expected_set) / len(expected_set), 6)


def compute_mrr(retrieved: Sequence[str], expected: Sequence[str]) -> float:
    """Compute Mean Reciprocal Rank (1 / rank of first expected match)."""
    expected_set = set(expected)
    if not expected_set:
        return 1.0
    deduped = list(dict.fromkeys(retrieved))
    for rank, item in enumerate(deduped, start=1):
        if item in expected_set:
            return round(1.0 / rank, 6)
    return 0.0


_JUDGE_SYSTEM_PROMPT = (
    "You are an objective RAG evaluation judge. Score the response in [0.0, 1.0] on four "
    "metrics and return JSON matching GenerationScores:\n"
    "- faithfulness: fraction of claims in the answer directly supported by the contexts.\n"
    "- answer_relevancy: how directly and completely the answer addresses the question.\n"
    "- context_precision: fraction of retrieved contexts that are useful for the question.\n"
    "- context_recall: fraction of reference_answer facts covered by the retrieved contexts."
)


class OllamaJudgeEvaluator:
    """Local Ollama structured-JSON judge scoring generation quality."""

    def __init__(self, chat_client: ChatClient) -> None:
        self._chat_client = chat_client

    def evaluate(
        self,
        example: GoldenExample,
        answer: str,
        contexts: Sequence[str],
        *,
        declined: bool,
    ) -> GenerationScores:
        """Score a single generated answer against contexts and reference answer."""
        if example.should_decline:
            if declined:
                return GenerationScores(
                    faithfulness=1.0,
                    answer_relevancy=1.0,
                    context_precision=1.0,
                    context_recall=1.0,
                )
            return GenerationScores(
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                context_recall=0.0,
            )

        if declined:
            return GenerationScores(
                faithfulness=1.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                context_recall=0.0,
            )

        joined_contexts = "\n---\n".join(contexts) if contexts else "(none)"
        messages = [
            ChatMessage(role="system", content=_JUDGE_SYSTEM_PROMPT),
            ChatMessage(
                role="user",
                content=(
                    f"Question: {example.question}\n"
                    f"Reference Answer: {example.reference_answer or '(not provided)'}\n"
                    f"Generated Answer: {answer}\n"
                    f"Retrieved Contexts:\n{joined_contexts}"
                ),
            ),
        ]
        raw = self._chat_client.chat(messages, json_schema=GenerationScores.model_json_schema())
        try:
            return GenerationScores.model_validate_json(raw)
        except ValidationError:
            return GenerationScores(
                faithfulness=0.0,
                answer_relevancy=0.0,
                context_precision=0.0,
                context_recall=0.0,
            )
