"""Deterministic text-to-integer seeds.

No global RNG is touched: callers create their own ``random.Random`` from the
returned integer.
"""
from __future__ import annotations

import hashlib


def derive_seed(text: str) -> int:
    """Derive a stable, non-negative integer from a seed string (SHA-256)."""
    if not isinstance(text, str) or not text:
        raise ValueError("seed text must be a non-empty string")
    digest = hashlib.sha256(text.encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "big")


def deck_seed_text(seed: str, hand_no: int) -> str:
    """Canonical text seed for a deck: ``{seed}:deck:{hand}``."""
    return f"{seed}:deck:{hand_no}"


def bot_seed_text(seed: str, bot_index: int) -> str:
    """Canonical text seed for a bot: ``{seed}:bot{index}``."""
    return f"{seed}:bot{bot_index}"
