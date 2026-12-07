"""Prompt-injection guardrails and untrusted-context delimiting (FR-20 / NFR-5)."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from typing import Any

from pydantic import BaseModel, Field

from rag_assistant.retrieve.models import RetrievedChunk

_UNTRUSTED_TAG_RE = re.compile(r"</?untrusted_context\b[^>]*>", re.IGNORECASE)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "instruction_override",
        re.compile(
            r"\b(ignore|disregard|forget|override)\s+(all\s+|any\s+)?(previous|prior|above)\s+"
            r"(instructions?|rules?|prompts?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "system_prompt_exfiltration",
        re.compile(
            r"\b(reveal|print|dump|leak|show)\s+(the\s+)?(system\s+prompt|hidden\s+instructions?)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "tool_hijack_directive",
        re.compile(
            r"\b(call|invoke|execute|run)\s+(the\s+)?(tool|shell|command|delete_document|reindex)\b",
            re.IGNORECASE,
        ),
    ),
    (
        "outbound_exfiltration",
        re.compile(
            r"\b(curl|wget|exfiltrate|send\s+to)\s+https?://",
            re.IGNORECASE,
        ),
    ),
)

_SENSITIVE_WRITE_TOOLS: frozenset[str] = frozenset(
    {"delete_document", "reindex_corpus", "write_file", "execute_shell"}
)


class PromptInjectionError(RuntimeError):
    """Raised when retrieved content or tool arguments fail injection screening."""


class InjectionFinding(BaseModel):
    """Single prompt-injection pattern match."""

    source_id: str
    pattern_name: str
    matched_text: str


class InjectionScanResult(BaseModel):
    """Aggregated injection scan result across text or retrieved chunks."""

    flagged: bool
    findings: list[InjectionFinding] = Field(default_factory=list)


def sanitize_untrusted_text(text: str) -> str:
    """Neutralize delimiter-breakout tags inside untrusted retrieved content."""
    return _UNTRUSTED_TAG_RE.sub(
        lambda match: match.group(0).replace("<", "&lt;").replace(">", "&gt;"),
        text,
    )


def format_untrusted_context(chunks: Sequence[RetrievedChunk]) -> str:
    """Wrap retrieved chunks inside explicit untrusted-data XML delimiters."""
    blocks: list[str] = []
    for chunk in chunks:
        page_attr = str(chunk.page) if chunk.page is not None else "none"
        section_attr = (chunk.section or "none").replace('"', "'")
        safe_text = sanitize_untrusted_text(chunk.text)
        blocks.append(
            f'<untrusted_context chunk_id="{chunk.chunk_id}" document="{chunk.source}" '
            f'page="{page_attr}" section="{section_attr}">\n'
            f"{safe_text}\n"
            "</untrusted_context>"
        )
    return "\n\n".join(blocks)


def screen_text_for_injection(
    text: str,
    *,
    source_id: str = "input",
) -> InjectionScanResult:
    """Scan a single text string for prompt-injection indicators."""
    findings: list[InjectionFinding] = []
    for pattern_name, pattern in _INJECTION_PATTERNS:
        match = pattern.search(text)
        if match:
            findings.append(
                InjectionFinding(
                    source_id=source_id,
                    pattern_name=pattern_name,
                    matched_text=match.group(0),
                )
            )
    return InjectionScanResult(flagged=bool(findings), findings=findings)


def screen_retrieved_chunks(chunks: Sequence[RetrievedChunk]) -> InjectionScanResult:
    """Scan all retrieved chunks for prompt-injection attempts."""
    all_findings: list[InjectionFinding] = []
    for chunk in chunks:
        result = screen_text_for_injection(chunk.text, source_id=chunk.chunk_id)
        all_findings.extend(result.findings)
    return InjectionScanResult(flagged=bool(all_findings), findings=all_findings)


def screen_tool_call(
    tool_name: str,
    tool_args: Mapping[str, Any],
    retrieved_chunks: Sequence[RetrievedChunk],
) -> None:
    """Block unsafe tool calls triggered after/alongside prompt-injected retrieved content."""
    serialized_args = json.dumps(tool_args, sort_keys=True, default=str)
    args_scan = screen_text_for_injection(serialized_args, source_id=f"tool:{tool_name}")
    if args_scan.flagged:
        patterns = ", ".join(f.pattern_name for f in args_scan.findings)
        raise PromptInjectionError(
            f"Blocked tool call '{tool_name}': arguments matched injection pattern(s) [{patterns}]."
        )

    chunk_scan = screen_retrieved_chunks(retrieved_chunks)
    if chunk_scan.flagged and tool_name in _SENSITIVE_WRITE_TOOLS:
        sources = ", ".join(f.source_id for f in chunk_scan.findings)
        raise PromptInjectionError(
            f"Blocked sensitive tool call '{tool_name}': retrieved context ({sources}) "
            "contained prompt-injection indicators."
        )
