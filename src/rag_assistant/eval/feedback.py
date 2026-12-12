"""User answer rating storage and golden-set promotion (FR-26)."""

from __future__ import annotations

import json
import os
import uuid
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from rag_assistant.agent import AgentTraceStep
from rag_assistant.eval.models import GoldenExample

RatingThumb = Literal["up", "down"]


class AnswerRating(BaseModel):
    """User rating and comment stored alongside the agent query trace."""

    rating_id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    thread_id: str | None = None
    question: str = Field(min_length=1)
    answer: str = Field(min_length=1)
    rating: RatingThumb
    score: int = Field(ge=1, le=5)
    comment: str = ""
    declined: bool = False
    cited_sources: list[str] = Field(default_factory=list)
    cited_chunk_ids: list[str] = Field(default_factory=list)
    trace: list[AgentTraceStep] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=lambda: datetime.now(UTC))


class FeedbackStore:
    """Atomic JSON store for answer ratings and golden-set promotion."""

    def __init__(self, qdrant_path: Path, collection_name: str) -> None:
        self._qdrant_path = qdrant_path
        self._path = qdrant_path / f"{collection_name}.ratings.json"

    @property
    def path(self) -> Path:
        """Return ratings store file path."""
        return self._path

    def list_all(self) -> list[AnswerRating]:
        """Return all stored ratings in insertion order."""
        if not self._path.is_file():
            return []
        raw = json.loads(self._path.read_text(encoding="utf-8"))
        return [AnswerRating.model_validate(item) for item in raw]

    def get(self, rating_id: str) -> AnswerRating | None:
        """Fetch a single rating by ID, or return None if absent."""
        for item in self.list_all():
            if item.rating_id == rating_id:
                return item
        return None

    def add(self, rating: AnswerRating) -> AnswerRating:
        """Persist a new AnswerRating atomically."""
        items = self.list_all()
        items.append(rating)
        self._qdrant_path.mkdir(parents=True, exist_ok=True)
        tmp_path = self._path.with_suffix(".ratings.json.tmp")
        serialized = [json.loads(item.model_dump_json()) for item in items]
        tmp_path.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self._path)
        return rating

    def promote_to_golden_set(
        self,
        rating_id: str,
        golden_path: Path,
        *,
        reference_answer: str | None = None,
    ) -> GoldenExample:
        """Convert a stored rating into a GoldenExample and upsert into ``golden_path``."""
        rating = self.get(rating_id)
        if rating is None:
            raise KeyError(f"Rating '{rating_id}' not found")

        example = GoldenExample(
            id=f"rated-{rating.rating_id}",
            question=rating.question,
            expected_sources=list(dict.fromkeys(rating.cited_sources)),
            expected_chunk_ids=list(dict.fromkeys(rating.cited_chunk_ids)),
            reference_answer=(
                reference_answer.strip()
                if reference_answer and reference_answer.strip()
                else rating.answer
            ),
            should_decline=rating.declined,
        )

        existing: list[GoldenExample] = []
        if golden_path.is_file():
            raw_text = golden_path.read_text(encoding="utf-8").strip()
            if raw_text:
                data = json.loads(raw_text)
                existing = [GoldenExample.model_validate(item) for item in data]

        updated = [item for item in existing if item.id != example.id]
        updated.append(example)

        golden_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = golden_path.with_suffix(".json.tmp")
        serialized = [json.loads(item.model_dump_json()) for item in updated]
        tmp_path.write_text(json.dumps(serialized, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, golden_path)
        return example
