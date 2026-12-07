"""Startup health checks for Ollama, required models, and embedded Qdrant (FR-23)."""

from __future__ import annotations

from typing import Literal

import httpx
from pydantic import BaseModel, Field
from qdrant_client import QdrantClient

from rag_assistant.config import (
    AppSettings,
    IndexCompatibilityError,
    IndexMetadataStore,
    ProfileName,
    assert_index_compatible,
)

HealthStatus = Literal["healthy", "unhealthy"]


class StartupHealthError(RuntimeError):
    """Raised when startup health checks fail."""


class ComponentHealth(BaseModel):
    """Health status for a single runtime dependency."""

    name: str
    healthy: bool
    detail: str
    remediation: str | None = None


class HealthReport(BaseModel):
    """Aggregated startup health report across Ollama, models, and Qdrant."""

    status: HealthStatus
    profile: ProfileName
    checks: list[ComponentHealth] = Field(default_factory=list)
    missing_models: list[str] = Field(default_factory=list)
    pull_commands: list[str] = Field(default_factory=list)


def _model_is_present(required: str, available_names: set[str]) -> bool:
    """Return True if the required model tag matches an installed Ollama model."""
    if ":" in required:
        return required in available_names
    return required in available_names or f"{required}:latest" in available_names


def _required_models(settings: AppSettings) -> list[str]:
    """Return deduplicated required Ollama model tags in deterministic order."""
    models = [settings.ollama.generator_model, settings.ollama.embedding_model]
    return list(dict.fromkeys(models))


def _check_ollama_and_models(
    settings: AppSettings,
    *,
    http_client: httpx.Client | None,
    timeout: float,
) -> tuple[ComponentHealth, ComponentHealth, list[str], list[str]]:
    """Verify Ollama reachability and presence of required model tags."""
    url = f"{settings.ollama.base_url.rstrip('/')}/api/tags"
    required = _required_models(settings)

    try:
        if http_client is not None:
            response = http_client.get(url, timeout=timeout)
        else:
            with httpx.Client(timeout=timeout) as client:
                response = client.get(url)
        response.raise_for_status()
        payload = response.json()
        raw_models = payload.get("models")
        if not isinstance(raw_models, list):
            raise ValueError("Ollama /api/tags response missing 'models' list")
        available = {
            str(entry["name"])
            for entry in raw_models
            if isinstance(entry, dict) and "name" in entry
        }
    except (httpx.HTTPError, ValueError, TypeError) as exc:
        remediation = "Start Ollama locally with: ollama serve"
        ollama_check = ComponentHealth(
            name="ollama",
            healthy=False,
            detail=f"Ollama unreachable or invalid response at {url}: {exc}",
            remediation=remediation,
        )
        models_check = ComponentHealth(
            name="models",
            healthy=False,
            detail="Cannot verify model tags while Ollama is unavailable",
            remediation=remediation,
        )
        pull_commands = [f"ollama pull {model}" for model in required]
        return ollama_check, models_check, required, pull_commands

    ollama_check = ComponentHealth(
        name="ollama",
        healthy=True,
        detail=(
            f"Ollama reachable at {settings.ollama.base_url} ({len(available)} models available)"
        ),
    )

    missing = [model for model in required if not _model_is_present(model, available)]
    pull_commands = [f"ollama pull {model}" for model in missing]

    if missing:
        models_check = ComponentHealth(
            name="models",
            healthy=False,
            detail=f"Missing required model tag(s): {', '.join(missing)}",
            remediation=" && ".join(pull_commands),
        )
    else:
        models_check = ComponentHealth(
            name="models",
            healthy=True,
            detail=f"All required models present: {', '.join(required)}",
        )

    return ollama_check, models_check, missing, pull_commands


def _check_qdrant(settings: AppSettings) -> ComponentHealth:
    """Verify embedded Qdrant storage opens cleanly and index metadata matches config."""
    qdrant_path = settings.storage.qdrant_path
    collection_name = settings.storage.collection_name
    reindex_cmd = f"rag-assistant reindex --profile {settings.profile}"

    try:
        qdrant_path.mkdir(parents=True, exist_ok=True)
        client = QdrantClient(path=str(qdrant_path))
        try:
            collection_exists = client.collection_exists(collection_name=collection_name)
        finally:
            client.close()
    except Exception as exc:
        return ComponentHealth(
            name="qdrant",
            healthy=False,
            detail=f"Failed to open embedded Qdrant at '{qdrant_path}': {exc}",
            remediation=reindex_cmd,
        )

    metadata = IndexMetadataStore(qdrant_path, collection_name).read()
    if metadata is None:
        return ComponentHealth(
            name="qdrant",
            healthy=True,
            detail=f"Qdrant ready at '{qdrant_path}' (index not yet initialized)",
        )

    try:
        assert_index_compatible(metadata, settings)
    except IndexCompatibilityError as exc:
        return ComponentHealth(
            name="qdrant",
            healthy=False,
            detail=str(exc),
            remediation=reindex_cmd,
        )

    if not collection_exists:
        return ComponentHealth(
            name="qdrant",
            healthy=False,
            detail=(f"Metadata exists for '{collection_name}', but Qdrant collection is missing."),
            remediation=reindex_cmd,
        )

    return ComponentHealth(
        name="qdrant",
        healthy=True,
        detail=(f"Qdrant ready at '{qdrant_path}' with compatible collection '{collection_name}'"),
    )


def run_health_check(
    settings: AppSettings,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = 2.0,
) -> HealthReport:
    """Run startup health checks across Ollama, required models, and embedded Qdrant."""
    ollama_check, models_check, missing_models, pull_commands = _check_ollama_and_models(
        settings,
        http_client=http_client,
        timeout=timeout,
    )
    qdrant_check = _check_qdrant(settings)
    checks = [ollama_check, models_check, qdrant_check]
    overall: HealthStatus = "healthy" if all(c.healthy for c in checks) else "unhealthy"
    return HealthReport(
        status=overall,
        profile=settings.profile,
        checks=checks,
        missing_models=missing_models,
        pull_commands=pull_commands,
    )


def ensure_healthy(
    settings: AppSettings,
    *,
    http_client: httpx.Client | None = None,
    timeout: float = 2.0,
) -> HealthReport:
    """Run health checks and raise StartupHealthError if any dependency is unhealthy."""
    report = run_health_check(settings, http_client=http_client, timeout=timeout)
    if report.status != "healthy":
        failed = [f"{c.name}: {c.detail}" for c in report.checks if not c.healthy]
        remediations = [c.remediation for c in report.checks if not c.healthy and c.remediation]
        hint = f" Remediation: {' | '.join(remediations)}" if remediations else ""
        raise StartupHealthError(f"Startup health check failed ({'; '.join(failed)}).{hint}")
    return report
