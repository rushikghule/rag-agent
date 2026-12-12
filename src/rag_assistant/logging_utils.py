"""Structured logging setup for CLI, API server, and agent step timing (NFR-4)."""

from __future__ import annotations

import logging
import sys

from rag_assistant.config.settings import LogLevel

_PACKAGE_LOGGER_NAME = "rag_assistant"
_LOG_FORMAT = "%(asctime)s %(levelname)s [%(name)s] %(message)s"


def configure_logging(level: LogLevel = "INFO") -> logging.Logger:
    """Configure deterministic console logging for ``rag_assistant``."""
    pkg_logger = logging.getLogger(_PACKAGE_LOGGER_NAME)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    pkg_logger.setLevel(numeric_level)

    if not pkg_logger.handlers:
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        pkg_logger.addHandler(handler)
    else:
        for handler in pkg_logger.handlers:
            handler.setLevel(numeric_level)

    pkg_logger.propagate = False
    return pkg_logger
