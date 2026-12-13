"""BotAPI v0 contract: observation, actions, decisions and bot protocol.

The contract is documented in ``docs/PLAN.md`` section 3.1.1. It is the
provisional v0 used by the heuristic track and is exercised heads-up.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from typing import Protocol, runtime_checkable, Sequence

__all__ = [
    "Action",
    "Bot",
    "Decision",
    "IllegalActionError",
    "Observation",
]

_CARD_PATTERN = re.compile(r"^[2-9TJQKA][cdhs]$")
_BOARD_SIZE = {"preflop": 0, "flop": 3, "turn": 4, "river": 5}


class IllegalActionError(ValueError):
    """Raised when an action is not part of the legal action mask."""


class Action(str, Enum):
    """The five discrete actions of the frozen action grid."""

    FOLD = "fold"
    CHECK_CALL = "check_call"
    HALF_POT = "half_pot"
    POT = "pot"
    ALL_IN = "all_in"


def _card(value: object, what: str) -> str:
    if not isinstance(value, str) or not _CARD_PATTERN.match(value):
        raise ValueError(f"invalid {what} card: {value!r}")
    return value


def _non_negative_int(value: object, what: str) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"{what} must be a non-negative int, got {value!r}")
    return value


@dataclass(frozen=True)
class Observation:
    """Public state plus the legal action mask for one seat.

    It deliberately carries no history, no current street bet and no deck:
    only the acting seat's own cards and the public board are exposed.
    """

    seat: int
    n_players: int
    n_opponents: int
    own_cards: tuple[str, ...]
    board: tuple[str, ...]
    street: str
    pot: int
    to_call: int
    stacks: tuple[int, ...]
    button_seat: int
    position: int
    legal_actions: frozenset[Action]

    def __post_init__(self) -> None:
        # Normalise sequence-like inputs to immutable shapes.
        if isinstance(self.own_cards, (str, bytes)) or isinstance(self.board, (str, bytes)):
            raise ValueError("own_cards and board must be sequences of cards")
        object.__setattr__(self, "own_cards", tuple(self.own_cards))
        object.__setattr__(self, "board", tuple(self.board))
        object.__setattr__(self, "stacks", tuple(self.stacks))
        object.__setattr__(self, "legal_actions", frozenset(self.legal_actions))

        if not isinstance(self.seat, int) or isinstance(self.seat, bool):
            raise ValueError(f"seat must be an int, got {self.seat!r}")
        if not (2 <= self.n_players <= 6):
            raise ValueError(f"n_players must be in 2..6, got {self.n_players!r}")
        if not (0 <= self.seat < self.n_players):
            raise ValueError(f"seat out of range: {self.seat!r}")
        if not (1 <= self.n_opponents <= self.n_players - 1):
            raise ValueError(f"n_opponents out of range: {self.n_opponents!r}")

        _non_negative_int(self.pot, "pot")
        _non_negative_int(self.to_call, "to_call")
        if not isinstance(self.stacks, tuple) or len(self.stacks) != self.n_players:
            raise ValueError(
                f"stacks must have one entry per player ({self.n_players})"
            )
        for index, stack in enumerate(self.stacks):
            _non_negative_int(stack, f"stacks[{index}]")

        if not (0 <= self.button_seat < self.n_players):
            raise ValueError(f"button_seat out of range: {self.button_seat!r}")
        expected = (self.seat - self.button_seat) % self.n_players
        if self.position != expected:
            raise ValueError(
                f"position {self.position!r} is incoherent with seat/button "
                f"(expected {expected})"
            )

        if self.street not in _BOARD_SIZE:
            raise ValueError(f"invalid street: {self.street!r}")
        if len(self.board) != _BOARD_SIZE[self.street]:
            raise ValueError(
                f"street {self.street!r} requires {_BOARD_SIZE[self.street]} "
                f"board cards, got {len(self.board)}"
            )
        if len(self.own_cards) != 2:
            raise ValueError(f"own_cards must have exactly 2 cards, got {len(self.own_cards)}")

        cards = [_card(card, "own") for card in self.own_cards]
        cards += [_card(card, "board") for card in self.board]
        if len(set(cards)) != len(cards):
            raise ValueError("duplicate card in own_cards/board")

        mask = self.legal_actions
        if not mask:
            raise ValueError("legal_actions must not be empty")
        if not all(isinstance(action, Action) for action in mask):
            raise ValueError("legal_actions must contain Action members")
        if Action.CHECK_CALL not in mask:
            raise ValueError("CHECK_CALL must always be legal")
        if Action.FOLD in mask and self.to_call <= 0:
            raise ValueError("FOLD is illegal when there is nothing to call")

    def check_action(self, action: Action) -> Action:
        """Return ``action`` if legal, otherwise raise :class:`IllegalActionError`."""
        if not isinstance(action, Action) or action not in self.legal_actions:
            raise IllegalActionError(f"illegal action: {action!r}")
        return action


@dataclass(frozen=True)
class Decision:
    """An action plus a short, human-readable reason.

    ``equity`` and ``pot_odds`` are optional because pre-flop Chen decisions
    and non-evaluating bots do not produce them.
    """

    action: Action
    reason: str
    equity: float | None = None
    pot_odds: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.action, Action):
            raise ValueError(f"action must be an Action, got {self.action!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("reason must be a non-empty string")
        for name in ("equity", "pot_odds"):
            value = getattr(self, name)
            if value is None:
                continue
            if not isinstance(value, (int, float)) or isinstance(value, bool):
                raise ValueError(f"{name} must be a number in [0, 1]")
            if not (0.0 <= float(value) <= 1.0):
                raise ValueError(f"{name} must be in [0, 1], got {value!r}")


@runtime_checkable
class Bot(Protocol):
    """Minimal decision interface shared by every bot."""

    def decide(self, observation: Observation) -> Decision:
        ...
