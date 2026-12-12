"""Local Ollama chat generation client (FR-4 / NFR-1)."""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from typing import Any, Literal, Protocol

import httpx
from pydantic import BaseModel

from rag_assistant.config import AppSettings

logger = logging.getLogger(__name__)


class ChatGenerationError(RuntimeError):
    """Raised when Ollama chat generation fails or returns an unexpected payload."""


class ChatMessage(BaseModel):
    """Single message in an Ollama chat prompt."""

    role: Literal["system", "user", "assistant"]
    content: str


class ChatClient(Protocol):
    """Abstract chat completion interface for local generation and testing."""

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Generate assistant text (or structured JSON string) for ``messages``."""
        ...


class OllamaChatClient:
    """Deterministic HTTP client calling Ollama's `/api/chat` endpoint."""

    def __init__(
        self,
        settings: AppSettings,
        *,
        http_client: httpx.Client | None = None,
        timeout: float | None = None,
    ) -> None:
        resolved_timeout = timeout if timeout is not None else settings.ollama.timeout_seconds
        if resolved_timeout <= 0:
            raise ValueError("timeout must be > 0")
        self._base_url = settings.ollama.base_url.rstrip("/")
        self._model = settings.ollama.generator_model
        self._temperature = settings.ollama.temperature
        self._seed = settings.ollama.seed
        self._think = settings.ollama.think
        self._num_predict = settings.ollama.num_predict
        self._num_ctx = settings.ollama.num_ctx
        self._http_client = http_client
        self._timeout = resolved_timeout

    def _post_chat(
        self,
        client: httpx.Client,
        messages: Sequence[ChatMessage],
        json_schema: dict[str, Any] | None,
    ) -> str:
        url = f"{self._base_url}/api/chat"
        body: dict[str, Any] = {
            "model": self._model,
            "messages": [msg.model_dump() for msg in messages],
            "stream": False,
            "think": self._think,
            "keep_alive": "15m",
            "options": {
                "temperature": self._temperature,
                "seed": self._seed,
            },
        }
        if self._num_predict is not None:
            body["options"]["num_predict"] = self._num_predict
        if self._num_ctx is not None:
            body["options"]["num_ctx"] = self._num_ctx
        if json_schema is not None:
            body["format"] = json_schema

        t0 = time.monotonic()
        try:
            response = client.post(url, json=body, timeout=self._timeout)
            response.raise_for_status()
            payload = response.json()
        except (httpx.HTTPError, ValueError) as exc:
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            logger.warning(
                "ollama_chat failed model=%s elapsed_ms=%.1f error=%s",
                self._model,
                elapsed_ms,
                exc,
            )
            raise ChatGenerationError(
                f"Ollama chat request failed for model '{self._model}': {exc}"
            ) from exc

        elapsed_ms = (time.monotonic() - t0) * 1000.0
        message = payload.get("message") if isinstance(payload, dict) else None
        if not isinstance(message, dict) or not isinstance(message.get("content"), str):
            raise ChatGenerationError("Ollama /api/chat response missing 'message.content' string")
        logger.info(
            "ollama_chat model=%s elapsed_ms=%.1f prompt_eval_count=%s eval_count=%s "
            "load_ms=%.1f prompt_eval_ms=%.1f eval_ms=%.1f",
            self._model,
            elapsed_ms,
            payload.get("prompt_eval_count"),
            payload.get("eval_count"),
            float(payload.get("load_duration") or 0) / 1_000_000.0,
            float(payload.get("prompt_eval_duration") or 0) / 1_000_000.0,
            float(payload.get("eval_duration") or 0) / 1_000_000.0,
        )
        return str(message["content"])

    def chat(
        self,
        messages: Sequence[ChatMessage],
        *,
        json_schema: dict[str, Any] | None = None,
    ) -> str:
        """Send chat messages to local Ollama and return the assistant's text content."""
        if not messages:
            raise ValueError("messages must not be empty")
        if self._http_client is not None:
            return self._post_chat(self._http_client, messages, json_schema)
        with httpx.Client(timeout=self._timeout) as client:
            return self._post_chat(client, messages, json_schema)
