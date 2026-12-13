"""PHH writing, loading and replay helpers.

Each hand is one file. The optional ``players`` field is filled with the bot
name on each seat for that hand; ``hand`` and ``winnings`` stay omitted so the
bytes are fully derived from the state and round-trippable.
"""
from __future__ import annotations

from pathlib import Path

from pokerkit import HandHistory

REQUIRED_FIELDS = (
    "variant",
    "antes",
    "blinds_or_straddles",
    "min_bet",
    "starting_stacks",
    "actions",
)


def validate_required(history: HandHistory) -> HandHistory:
    """Raise if a required PHH field is missing or empty."""
    for name in REQUIRED_FIELDS:
        value = getattr(history, name)
        if value is None:
            raise ValueError(f"PHH is missing required field {name!r}")
        if name == "actions" and not value:
            raise ValueError("PHH has no actions")
    return history


def final_payoffs(history: HandHistory) -> list[int]:
    """Replay ``history`` and return the final per-seat payoffs."""
    final_state = None
    for final_state, _action in history.state_actions:
        pass
    if final_state is None:
        raise ValueError("PHH produced no states")
    return list(final_state.payoffs)


def write_phh(text: str, path: str | Path) -> Path:
    """Write PHH text to ``path`` and return the path."""
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(text, encoding="utf-8")
    return destination


def read_phh_text(path: str | Path) -> str:
    return Path(path).read_text(encoding="utf-8")


def load_phh(path: str | Path) -> HandHistory:
    """Load a PHH file and validate the required fields."""
    return validate_required(HandHistory.loads(read_phh_text(path)))
