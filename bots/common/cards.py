"""A single 52-card deck and seeded shuffling owned by the dealer.

PokerKit's internal deck is never consulted for card selection: the runner
draws every hole card, burn and board card from :class:`Deck`, so a card can
never repeat.
"""
from __future__ import annotations

import random

from bots.common.seeding import derive_seed

RANKS = "23456789TJQKA"
SUITS = "cdhs"
STANDARD_DECK: tuple[str, ...] = tuple(rank + suit for rank in RANKS for suit in SUITS)


def validate_card(card: str) -> str:
    """Return ``card`` if it is a canonical two-character card, else raise."""
    if (
        not isinstance(card, str)
        or len(card) != 2
        or card[0] not in RANKS
        or card[1] not in SUITS
    ):
        raise ValueError(f"invalid card: {card!r}")
    return card


class Deck:
    """A 52-card deck shuffled deterministically from a text seed."""

    def __init__(self, seed_text: str) -> None:
        if len(STANDARD_DECK) != len(set(STANDARD_DECK)):
            raise AssertionError("standard deck contains duplicates")
        cards = list(STANDARD_DECK)
        random.Random(derive_seed(seed_text)).shuffle(cards)
        self._cards: list[str] = cards

    def __len__(self) -> int:
        return len(self._cards)

    @property
    def remaining(self) -> tuple[str, ...]:
        return tuple(self._cards)

    def draw(self, count: int = 1) -> list[str]:
        """Remove and return ``count`` distinct cards from the top."""
        if not isinstance(count, int) or count < 0:
            raise ValueError(f"count must be a non-negative int, got {count!r}")
        if count > len(self._cards):
            raise ValueError(
                f"cannot draw {count} cards, only {len(self._cards)} left"
            )
        drawn = self._cards[-count:] if count else []
        if count:
            del self._cards[-count:]
        return drawn
