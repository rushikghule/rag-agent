"""Deterministic unit tests for FR-26 answer ratings and golden-set promotion."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_assistant.agent import AgentTraceStep
from rag_assistant.eval import AnswerRating, FeedbackStore, load_golden_set


def test_feedback_store_and_golden_set_promotion(tmp_path: Path) -> None:
    """Ratings persist with traces and promote idempotently into loadable golden sets."""
    qdrant_dir = tmp_path / "qdrant"
    store = FeedbackStore(qdrant_dir, "fb_kb")
    assert store.list_all() == []

    trace = [
        AgentTraceStep(
            step_index=0,
            node="retrieve",
            inputs_summary="What is RRF?",
            retrieved_chunk_ids=["arch.md#c0000"],
            scores=[0.91],
            decision="retrieved_1_chunks",
        )
    ]
    saved = store.add(
        AnswerRating(
            rating_id="r1",
            thread_id="sess-1",
            question="What is RRF?",
            answer="Reciprocal Rank Fusion merges dense and sparse rankings.",
            rating="up",
            score=5,
            comment="Clear and well cited.",
            cited_sources=["arch.md", "arch.md"],
            cited_chunk_ids=["arch.md#c0000"],
            trace=trace,
        )
    )

    loaded = store.list_all()
    assert len(loaded) == 1
    assert loaded[0].trace == trace
    assert loaded[0].comment == "Clear and well cited."
    assert store.get("r1") == saved

    golden_path = tmp_path / "golden.json"
    promoted1 = store.promote_to_golden_set("r1", golden_path)
    assert promoted1.id == "rated-r1"
    assert promoted1.expected_sources == ["arch.md"]
    assert promoted1.expected_chunk_ids == ["arch.md#c0000"]

    # Re-promoting with an edited reference answer updates in place without duplicates.
    promoted2 = store.promote_to_golden_set(
        "r1",
        golden_path,
        reference_answer="RRF merges dense and sparse sub-query rankings.",
    )
    examples = load_golden_set(golden_path)
    assert len(examples) == 1
    assert examples[0] == promoted2

    with pytest.raises(KeyError, match="not found"):
        store.promote_to_golden_set("missing", golden_path)
