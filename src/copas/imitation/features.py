"""Fixed-width state encoding for 2- to 6-player Texas Hold'em."""

from collections.abc import Sequence
from math import isfinite
from typing import Any

from copas.imitation.actions import PokerAction

MAX_PLAYERS = 6
RECENT_ACTIONS = 8
CARD_COUNT = 52
ACTION_ORDER = tuple(PokerAction)
STREET_COUNT = 4
FEATURE_SIZE = (
    CARD_COUNT * 3  # two private cards and the board
    + MAX_PLAYERS * 4  # pots, stacks, bets, and active-player flags
    + MAX_PLAYERS  # actor position
    + 5  # player count: 2 through 6
    + STREET_COUNT
    + RECENT_ACTIONS * (MAX_PLAYERS + len(ACTION_ORDER))
)
PLAYER_COUNT_FEATURE_START = CARD_COUNT * 3 + MAX_PLAYERS * 4 + MAX_PLAYERS

_RANKS = "23456789TJQKA"
_SUITS = "cdhs"


def _card_index(card: Any) -> int | None:
    card_text = card if isinstance(card, str) else repr(card)
    if "?" in card_text:
        return None
    if len(card_text) != 2 or card_text[0] not in _RANKS or card_text[1] not in _SUITS:
        raise ValueError(f"unsupported card notation: {card_text!r}")
    return _RANKS.index(card_text[0]) * len(_SUITS) + _SUITS.index(card_text[1])


def encode_state(
    state: Any,
    actor_index: int,
    recent_actions: Sequence[tuple[int, PokerAction]],
    big_blind: int,
) -> tuple[float, ...]:
    """Encode a PokerKit decision state into a deterministic 283-value vector.

    Card presence is one-hot. Chip amounts are normalized to a 100-big-blind
    stack, and player-indexed values follow PokerKit's position ordering.
    """
    player_count = state.player_count
    if not 2 <= player_count <= MAX_PLAYERS:
        raise ValueError(f"expected 2–6 players, got {player_count}")
    if not 0 <= actor_index < player_count:
        raise ValueError(f"actor index {actor_index} is outside the table")
    if big_blind <= 0:
        raise ValueError("big_blind must be positive")

    features: list[float] = []
    hole_cards = state.hole_cards[actor_index]
    if len(hole_cards) != 2:
        raise ValueError("the acting player's two private cards are unavailable")

    private_card_indices = [_card_index(card) for card in hole_cards]
    if any(card_index is None for card_index in private_card_indices):
        raise ValueError("the acting player's private cards are hidden")
    for card_index in sorted(private_card_indices):
        features.extend(1.0 if i == card_index else 0.0 for i in range(CARD_COUNT))

    board = tuple(state.get_board_cards(0))
    board_indices = {_card_index(card) for card in board}
    board_indices.discard(None)
    for i in range(CARD_COUNT):
        features.append(1.0 if i in board_indices else 0.0)

    chip_scale = float(big_blind * 100)
    for amounts in (
        tuple(state.pot_amounts),
        tuple(state.stacks),
        tuple(state.bets),
    ):
        if len(amounts) > MAX_PLAYERS:
            raise ValueError("state has more than six chip values")
        normalized = [float(value) / chip_scale for value in amounts]
        if not all(isfinite(value) for value in normalized):
            raise ValueError("chip amounts must be finite")
        features.extend(normalized)
        features.extend(0.0 for _ in range(MAX_PLAYERS - len(amounts)))

    statuses = tuple(state.statuses)
    features.extend(float(bool(status)) for status in statuses)
    features.extend(0.0 for _ in range(MAX_PLAYERS - len(statuses)))

    features.extend(1.0 if i == actor_index else 0.0 for i in range(MAX_PLAYERS))
    features.extend(1.0 if n == player_count else 0.0 for n in range(2, MAX_PLAYERS + 1))

    street_index = state.street_index
    if street_index is None or not 0 <= street_index < STREET_COUNT:
        raise ValueError(f"unsupported street index: {street_index!r}")
    features.extend(1.0 if i == street_index else 0.0 for i in range(STREET_COUNT))

    action_indices = {action: i for i, action in enumerate(ACTION_ORDER)}
    history = list(recent_actions[-RECENT_ACTIONS:])
    padded_history: list[tuple[int, PokerAction] | None] = (
        [None] * (RECENT_ACTIONS - len(history)) + history
    )
    for event in padded_history:
        if event is None:
            features.extend(0.0 for _ in range(MAX_PLAYERS + len(ACTION_ORDER)))
            continue
        position, action = event
        features.extend(1.0 if i == position else 0.0 for i in range(MAX_PLAYERS))
        features.extend(
            1.0 if i == action_indices[action] else 0.0
            for i in range(len(ACTION_ORDER))
        )

    if len(features) != FEATURE_SIZE:
        raise AssertionError(f"feature width is {len(features)}, expected {FEATURE_SIZE}")
    return tuple(features)
