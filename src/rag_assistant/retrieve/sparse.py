"""Deterministic sparse vector encoding for Qdrant keyword/hybrid search (FR-4 / FR-15)."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter

_TOKEN_RE = re.compile(r"[a-z0-9_]+")
_INDEX_MASK = 0x7FFFFFFF


def _token_to_index(token: str) -> int:
    """Hash a normalized token deterministically into a non-negative 31-bit bucket."""
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
    return int.from_bytes(digest, byteorder="big", signed=False) & _INDEX_MASK


def compute_sparse_vector(text: str) -> tuple[list[int], list[float]]:
    """Compute sorted sparse (indices, log-TF values) for a text string."""
    tokens = _TOKEN_RE.findall(text.lower())
    if not tokens:
        return [], []

    counts: Counter[int] = Counter(_token_to_index(token) for token in tokens)
    sorted_items = sorted(counts.items(), key=lambda item: item[0])
    indices = [idx for idx, _ in sorted_items]
    values = [1.0 + math.log(freq) for _, freq in sorted_items]
    return indices, values
