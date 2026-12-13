"""Versioned heuristic thresholds with their provenance.

The JSON file is the single source of numbers; this module only loads and
validates it. All values are provisional v1 and are meant to be replaced by
the genetic calibration later.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

DEFAULT_PATH = Path(__file__).parent / "config" / "v1.json"
EXPECTED_VERSION = "v1"


@dataclass(frozen=True)
class Config:
    version: str
    open_raise_at: int
    call_raise_at: int
    reraise_at: int
    premium_at: int
    bb_raise_at: int
    raise_margin: float
    strong_margin: float


def _positive_int(block: dict, key: str) -> int:
    if key not in block:
        raise ValueError(f"missing threshold {key!r}")
    value = block[key]
    if not isinstance(value, int) or isinstance(value, bool) or value < 1:
        raise ValueError(f"{key} must be a positive int, got {value!r}")
    return value


def _margin(block: dict, key: str) -> float:
    if key not in block:
        raise ValueError(f"missing threshold {key!r}")
    value = block[key]
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        raise ValueError(f"{key} must be a number, got {value!r}")
    return float(value)


def validate_config(config: Config) -> Config:
    if config.version != EXPECTED_VERSION:
        raise ValueError(f"unsupported config version: {config.version!r}")
    if config.open_raise_at > config.premium_at:
        raise ValueError("open_raise_at must not exceed premium_at")
    if not (config.call_raise_at <= config.reraise_at <= config.premium_at):
        raise ValueError("expected call_raise_at <= reraise_at <= premium_at")
    if config.bb_raise_at > config.premium_at:
        raise ValueError("bb_raise_at must not exceed premium_at")
    if not (0.0 <= config.raise_margin < config.strong_margin <= 1.0):
        raise ValueError("expected 0 <= raise_margin < strong_margin <= 1")
    return config


def load_config(path: str | Path | None = None) -> Config:
    """Load, validate and return the versioned config."""
    source = Path(path) if path is not None else DEFAULT_PATH
    data = json.loads(source.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("config root must be an object")
    preflop = data.get("preflop")
    postflop = data.get("postflop")
    if not isinstance(preflop, dict) or not isinstance(postflop, dict):
        raise ValueError("config must contain 'preflop' and 'postflop' objects")
    config = Config(
        version=data.get("version", ""),
        open_raise_at=_positive_int(preflop, "open_raise_at"),
        call_raise_at=_positive_int(preflop, "call_raise_at"),
        reraise_at=_positive_int(preflop, "reraise_at"),
        premium_at=_positive_int(preflop, "premium_at"),
        bb_raise_at=_positive_int(preflop, "bb_raise_at"),
        raise_margin=_margin(postflop, "raise_margin"),
        strong_margin=_margin(postflop, "strong_margin"),
    )
    return validate_config(config)
