"""Tests for the rag-assistant CLI commands (FR-24)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from rag_assistant.cli import main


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
    """`reindex` creates the Qdrant collection and metadata using active overrides."""
    qdrant_dir = tmp_path / "qdrant_cli"
    monkeypatch.setenv("RAG_STORAGE__QDRANT_PATH", str(qdrant_dir))
    monkeypatch.setenv("RAG_STORAGE__COLLECTION_NAME", "cli_kb")

    exit_code = main(["reindex", "--profile", "dev"])
    captured = capsys.readouterr()

    assert exit_code == 0
    payload = json.loads(captured.out)
    assert payload["status"] == "reindexed"
    assert payload["profile"] == "dev"
    assert payload["metadata"]["collection_name"] == "cli_kb"
    assert (qdrant_dir / "cli_kb.metadata.json").is_file()
