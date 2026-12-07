"""Deterministic unit tests for startup health checks (FR-23)."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from rag_assistant.cli import main
from rag_assistant.config import AppSettings, load_settings, reindex_collection
from rag_assistant.health import (
    HealthReport,
    StartupHealthError,
    ensure_healthy,
    run_health_check,
)


def _settings(tmp_path: Path) -> AppSettings:
    return load_settings(
        profile="local",
        storage={
            "qdrant_path": tmp_path / "qdrant",
            "corpus_dir": tmp_path / "corpus",
            "collection_name": "health_kb",
        },
    )


def _mock_client(tags: list[str] | None = None, *, status_code: int = 200) -> httpx.Client:
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path != "/api/tags":
            return httpx.Response(404)
        if status_code != 200:
            return httpx.Response(status_code, json={"error": "server error"})
        models = [{"name": tag} for tag in (tags or [])]
        return httpx.Response(200, json={"models": models})

    return httpx.Client(transport=httpx.MockTransport(handler))


def test_health_check_passes_when_ollama_models_and_qdrant_ready(tmp_path: Path) -> None:
    """Healthy status when Ollama serves both required models and Qdrant is ready."""
    settings = _settings(tmp_path)
    reindex_collection(settings)
    client = _mock_client(["qwen3.5:4b", "qwen3-embedding:0.6b"])

    report = run_health_check(settings, http_client=client)

    assert report.status == "healthy"
    assert report.missing_models == []
    assert report.pull_commands == []
    assert all(check.healthy for check in report.checks)


def test_health_check_reports_exact_missing_models_and_pull_commands(tmp_path: Path) -> None:
    """Missing model tags are listed in order with exact `ollama pull` commands."""
    settings = _settings(tmp_path)
    client = _mock_client(["qwen3.5:4b"])

    report = run_health_check(settings, http_client=client)

    assert report.status == "unhealthy"
    assert report.missing_models == ["qwen3-embedding:0.6b"]
    assert report.pull_commands == ["ollama pull qwen3-embedding:0.6b"]
    models_check = next(c for c in report.checks if c.name == "models")
    assert models_check.healthy is False
    assert models_check.remediation == "ollama pull qwen3-embedding:0.6b"


def test_health_check_tag_matching_strict_vs_untagged(tmp_path: Path) -> None:
    """Explicit tags require exact match; untagged names match `:latest`."""
    settings = _settings(tmp_path)
    client_wrong_tag = _mock_client(["qwen3.5:9b", "qwen3-embedding:0.6b"])
    report_wrong = run_health_check(settings, http_client=client_wrong_tag)
    assert report_wrong.missing_models == ["qwen3.5:4b"]

    untagged_settings = settings.model_copy(
        update={
            "ollama": settings.ollama.model_copy(
                update={
                    "generator_model": "qwen3.5:4b",
                    "embedding_model": "embeddinggemma",
                }
            )
        }
    )
    client_latest = _mock_client(["qwen3.5:4b", "embeddinggemma:latest"])
    report_latest = run_health_check(untagged_settings, http_client=client_latest)
    assert report_latest.status == "healthy"


def test_health_check_handles_unreachable_ollama(tmp_path: Path) -> None:
    """Connection errors mark ollama and models unhealthy with `ollama serve` remediation."""
    settings = _settings(tmp_path)

    def failing_handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("connection refused", request=request)

    client = httpx.Client(transport=httpx.MockTransport(failing_handler))
    report = run_health_check(settings, http_client=client)

    assert report.status == "unhealthy"
    assert report.missing_models == ["qwen3.5:4b", "qwen3-embedding:0.6b"]
    assert report.pull_commands == [
        "ollama pull qwen3.5:4b",
        "ollama pull qwen3-embedding:0.6b",
    ]
    ollama_check = next(c for c in report.checks if c.name == "ollama")
    assert ollama_check.healthy is False
    assert ollama_check.remediation == "Start Ollama locally with: ollama serve"


def test_health_check_detects_incompatible_index_metadata(tmp_path: Path) -> None:
    """Incompatible persisted index metadata fails the qdrant check with reindex hint."""
    settings = _settings(tmp_path)
    reindex_collection(settings)

    mismatched = settings.model_copy(
        update={
            "ollama": settings.ollama.model_copy(update={"embedding_dimension": 768}),
        }
    )
    client = _mock_client(["qwen3.5:4b", "qwen3-embedding:0.6b"])
    report = run_health_check(mismatched, http_client=client)

    assert report.status == "unhealthy"
    qdrant_check = next(c for c in report.checks if c.name == "qdrant")
    assert qdrant_check.healthy is False
    assert qdrant_check.remediation == "rag-assistant reindex --profile local"


def test_ensure_healthy_raises_on_failure_and_returns_on_success(tmp_path: Path) -> None:
    """ensure_healthy gates startup by raising StartupHealthError when unhealthy."""
    settings = _settings(tmp_path)

    ok_client = _mock_client(["qwen3.5:4b", "qwen3-embedding:0.6b"])
    ok_report = ensure_healthy(settings, http_client=ok_client)
    assert ok_report.status == "healthy"

    bad_client = _mock_client([], status_code=503)
    with pytest.raises(StartupHealthError, match="Startup health check failed"):
        ensure_healthy(settings, http_client=bad_client)


def test_cli_health_exit_codes(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """`rag-assistant health` exits 0 when healthy and 1 when unhealthy."""
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(tmp_path / "qdrant"))

    healthy_report = HealthReport(status="healthy", profile="local")
    monkeypatch.setattr("rag_assistant.cli.run_health_check", lambda _s: healthy_report)
    assert main(["health", "--profile", "local"]) == 0
    assert json.loads(capsys.readouterr().out)["status"] == "healthy"

    unhealthy_report = HealthReport(
        status="unhealthy",
        profile="local",
        missing_models=["qwen3.5:4b"],
        pull_commands=["ollama pull qwen3.5:4b"],
    )
    monkeypatch.setattr("rag_assistant.cli.run_health_check", lambda _s: unhealthy_report)
    assert main(["health", "--profile", "local"]) == 1
    assert json.loads(capsys.readouterr().out)["missing_models"] == ["qwen3.5:4b"]
