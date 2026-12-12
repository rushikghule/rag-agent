"""Tests for the rag-assistant CLI commands (FR-24)."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from rag_assistant.agent import AgentRunResult, AgentTraceStep, Citation, RagResponse
from rag_assistant.cli import main
from rag_assistant.eval import EvalReport, EvalSummaryMetrics
from rag_assistant.health import StartupHealthError
from rag_assistant.ingest import SyncReport
from rag_assistant.retrieve import MetadataFilter


def test_cli_config_show_prints_valid_json(capsys: pytest.CaptureFixture[str]) -> None:
    """`config show` outputs valid JSON for the requested profile."""
    exit_code = main(["config", "show", "--profile", "eval"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["profile"] == "eval"
    assert payload["storage"]["collection_name"] == "knowledge_base_eval"


def test_cli_reindex_builds_collection_in_configured_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`reindex --yes` creates the Qdrant collection and metadata; without approval it rejects."""
    qdrant_dir = tmp_path / "qdrant_cli"
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(qdrant_dir))
    monkeypatch.setenv("RAG_STORAGE__COLLECTION_NAME", "cli_kb")

    # Without --yes (and non-interactive stdin), HITL interrupt rejects reindex cleanly.
    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert main(["reindex", "--profile", "dev"]) == 1
    assert json.loads(capsys.readouterr().err)["status"] == "rejected"

    exit_code = main(["reindex", "--profile", "dev", "--yes"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["status"] == "reindexed"
    assert payload["profile"] == "dev"
    assert payload["metadata"]["collection_name"] == "cli_kb"
    assert (qdrant_dir / "cli_kb.metadata.json").is_file()


def test_cli_ingest_success_and_health_failure(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ingest` returns 0 on sync success and 1 on startup health failure."""
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("RAG_STORAGE__CORPUS_DIR", str(tmp_path / "corpus"))

    def fail_health(_settings: object) -> object:
        raise StartupHealthError("ollama down")

    monkeypatch.setattr("rag_assistant.cli.ensure_healthy", fail_health)
    assert main(["ingest", "--profile", "local"]) == 1
    assert "ollama down" in capsys.readouterr().err

    monkeypatch.setattr(
        "rag_assistant.cli.sync_corpus",
        lambda settings, embedder: SyncReport(
            collection_name=settings.storage.collection_name,
            ingested_files=["doc.md"],
            chunks_upserted=2,
            total_chunks_indexed=2,
        ),
    )
    exit_code = main(["ingest", "--profile", "local", "--skip-health-check"])
    assert exit_code == 0
    out_payload = json.loads(capsys.readouterr().out)
    assert out_payload["ingested_files"] == ["doc.md"]
    assert out_payload["total_chunks_indexed"] == 2


def test_cli_ask_prints_rag_response_json(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ask` outputs validated RagResponse JSON and passes optional metadata filters."""
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))
    captured_filters: list[MetadataFilter | None] = []

    def fake_answer(
        question: str,
        settings: object,
        *,
        retriever: object,
        chat_client: object,
        filters: MetadataFilter | None = None,
    ) -> RagResponse:
        captured_filters.append(filters)
        return RagResponse(
            answer=f"Grounded answer to: {question}",
            citations=[
                Citation(
                    document="doc.md",
                    chunk_id="doc.md#c0000",
                    supporting_excerpt="Grounded excerpt.",
                )
            ],
        )

    monkeypatch.setattr("rag_assistant.cli.answer_question", fake_answer)

    exit_code = main(
        [
            "ask",
            "What is local RAG?",
            "--profile",
            "local",
            "--skip-health-check",
            "--baseline",
            "--source",
            "doc.md",
            "--doc-type",
            "md",
            "--tag",
            "policy",
            "--date-from",
            "2026-01-01",
            "--date-to",
            "2026-12-31",
        ]
    )
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["declined"] is False
    assert payload["citations"][0]["chunk_id"] == "doc.md#c0000"
    assert captured_filters[0] == MetadataFilter(
        sources=["doc.md"],
        doc_types=["md"],
        tags=["policy"],
        date_from=date(2026, 1, 1),
        date_to=date(2026, 12, 31),
    )


def test_cli_ask_agent_with_trace(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`ask --trace` runs the LangGraph agent and prints full response + trace JSON."""
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setattr(
        "rag_assistant.cli.run_agent",
        lambda question, settings, retriever, chat_client, **kwargs: AgentRunResult(
            response=RagResponse(answer="Hello!", citations=[], declined=False),
            route="direct_answer",
            trace=[
                AgentTraceStep(
                    step_index=0,
                    node="contextualize",
                    inputs_summary=question,
                    decision="single_turn_passthrough",
                )
            ],
        ),
    )

    exit_code = main(["ask", "Hi", "--profile", "local", "--skip-health-check", "--trace"])
    assert exit_code == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["route"] == "direct_answer"
    assert payload["response"]["answer"] == "Hello!"
    assert payload["trace"][0]["node"] == "contextualize"


def test_cli_delete_doc_requires_approval(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`delete-doc` rejects without approval and deletes corpus file with `--yes`."""
    corpus_dir = tmp_path / "corpus"
    corpus_dir.mkdir()
    target = corpus_dir / "temp.md"
    target.write_text("# Temp\nDelete me.", encoding="utf-8")

    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))
    monkeypatch.setenv("RAG_STORAGE__CORPUS_DIR", str(corpus_dir))

    monkeypatch.setattr("builtins.input", lambda _prompt: "n")
    assert main(["delete-doc", "temp.md", "--profile", "local"]) == 1
    assert target.is_file()
    assert json.loads(capsys.readouterr().err)["status"] == "rejected"

    assert main(["delete-doc", "temp.md", "--profile", "local", "--yes"]) == 0
    assert not target.exists()
    assert json.loads(capsys.readouterr().out)["status"] == "executed"


def test_cli_eval_updates_baseline_and_fails_on_regression(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`eval` exits 0 when passing/updating baseline and 1 on metric regression."""
    golden_file = tmp_path / "golden.json"
    golden_file.write_text(
        json.dumps([{"id": "1", "question": "Hi?", "should_decline": True}]),
        encoding="utf-8",
    )
    baseline_file = tmp_path / "baseline.json"
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))

    perfect = EvalSummaryMetrics(
        recall_at_k=1.0,
        mrr=1.0,
        faithfulness=1.0,
        answer_relevancy=1.0,
        context_precision=1.0,
        context_recall=1.0,
        refusal_accuracy=1.0,
        mean_latency_ms=5.0,
    )
    monkeypatch.setattr(
        "rag_assistant.cli.run_evaluation",
        lambda settings, examples, retriever, chat_client, baseline: EvalReport(
            profile=settings.profile,
            retrieval_mode=settings.retrieval.mode,
            k=settings.retrieval.top_k,
            total_examples=len(examples),
            metrics=perfect,
            regressions=[],
            passed=True,
        ),
    )

    assert (
        main(
            [
                "eval",
                "--golden-set",
                str(golden_file),
                "--baseline-file",
                str(baseline_file),
                "--update-baseline",
                "--skip-health-check",
            ]
        )
        == 0
    )
    assert baseline_file.is_file()
    assert json.loads(capsys.readouterr().out)["passed"] is True

    # Now mock a regression run -> exit code 1.
    monkeypatch.setattr(
        "rag_assistant.cli.run_evaluation",
        lambda settings, examples, retriever, chat_client, baseline: EvalReport(
            profile=settings.profile,
            retrieval_mode=settings.retrieval.mode,
            k=settings.retrieval.top_k,
            total_examples=len(examples),
            metrics=perfect.model_copy(update={"recall_at_k": 0.4}),
            regressions=["recall_at_k=0.4000 dropped below baseline 1.0000"],
            passed=False,
        ),
    )
    assert (
        main(
            [
                "eval",
                "--golden-set",
                str(golden_file),
                "--baseline-file",
                str(baseline_file),
                "--skip-health-check",
            ]
        )
        == 1
    )
    assert json.loads(capsys.readouterr().out)["passed"] is False
