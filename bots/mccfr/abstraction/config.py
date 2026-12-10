"""Frozen, versioned definition of the heads-up MCCFR abstraction.

Every consumer (bucketing, training, blueprint loading) reads parameters from here and
checks the version, instead of hard-coding bucket counts or betting rules.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

STREETS = ("preflop", "flop", "turn", "river")
DEFAULT_PATH = Path(__file__).with_name("abstraction_v1.json")


class AbstractionVersionError(ValueError):
    pass


@dataclass(frozen=True)
class Abstraction:
    version: str
    stack: int
    blinds: tuple[int, int]
    buckets: dict[str, int]
    bucketing: dict[str, str]
    actions: tuple[str, ...]
    max_raises: dict[str, int]
    all_in_rule: str
    infosets_total: int
    infoset_ceiling: int
    report: str | None


def expected_version(buckets: dict[str, int], max_raises: dict[str, int]) -> str:
    """Version string derived from the parameters, e.g. v1-169-100-50-30-r2."""
    raises = sorted(set(max_raises[s] for s in STREETS))
    raise_tag = str(raises[0]) if len(raises) == 1 else "-".join(str(max_raises[s]) for s in STREETS)
    return "v1-" + "-".join(str(buckets[s]) for s in STREETS) + f"-r{raise_tag}"


def load_abstraction(path: Path = DEFAULT_PATH) -> Abstraction:
    raw = json.loads(Path(path).read_text())
    abstraction = Abstraction(
        version=raw["version"],
        stack=raw["stack"],
        blinds=tuple(raw["blinds"]),
        buckets={s: raw["buckets"][s] for s in STREETS},
        bucketing={s: raw["bucketing"][s] for s in STREETS},
        actions=tuple(raw["actions"]),
        max_raises={s: raw["max_raises"][s] for s in STREETS},
        all_in_rule=raw["all_in_rule"],
        infosets_total=raw["sizing"]["infosets_total"],
        infoset_ceiling=raw["sizing"]["ceiling"],
        report=raw["sizing"]["report"],
    )
    derived = expected_version(abstraction.buckets, abstraction.max_raises)
    if abstraction.version != derived:
        raise AbstractionVersionError(
            f"{path}: version {abstraction.version!r} does not match its parameters ({derived!r})"
        )
    return abstraction


def check_version(expected: str, abstraction: Abstraction | None = None) -> None:
    """Raise if a consumer built for `expected` would read a different abstraction."""
    actual = (abstraction or load_abstraction()).version
    if expected != actual:
        raise AbstractionVersionError(
            f"abstraction version mismatch: expected {expected!r}, configured {actual!r}"
        )


ABSTRACTION_VERSION = load_abstraction().version
