"""The Chen formula for pre-flop hand strength.

Source: ThePokerBank, "Chen formula",
https://www.thepokerbank.com/strategy/basic/starting-hand-selection/chen-formula/,
accessed 2026-12-12.

Rules implemented: only the highest card scores; a pair doubles the card value
with a floor; suited adds a bonus; the gap between ranks is discounted
non-linearly; a small connector bonus applies below the queen; the final score
is rounded up with ``math.ceil``. The rounded result is an integer.
"""
from __future__ import annotations

import math

from bots.common.cards import validate_card

# Chen high-card values; low cards score half their pip value.
_HIGH_CARD_VALUE = {
    "A": 10.0,
    "K": 8.0,
    "Q": 7.0,
    "J": 6.0,
    "T": 5.0,
    "9": 4.5,
    "8": 4.0,
    "7": 3.5,
    "6": 3.0,
    "5": 2.5,
    "4": 2.0,
    "3": 1.5,
    "2": 1.0,
}

# Pip order: deuce=2 ... ace=14.
_RANK_ORDER = {rank: index + 2 for index, rank in enumerate("23456789TJQKA")}
_QUEEN = _RANK_ORDER["Q"]


def _split(card: str) -> tuple[str, str]:
    validate_card(card)
    return card[0], card[1]


def _gap_discount(gap: int) -> int:
    if gap <= 0:
        return 0
    if gap == 1:
        return -1
    if gap == 2:
        return -2
    if gap == 3:
        return -4
    return -5


def chen_score(card1: str, card2: str) -> int:
    """Return the Chen score of two hole cards as an integer."""
    rank1, suit1 = _split(card1)
    rank2, suit2 = _split(card2)
    order1, order2 = _RANK_ORDER[rank1], _RANK_ORDER[rank2]

    if rank1 == rank2:
        score = max(_HIGH_CARD_VALUE[rank1] * 2, 5.0)
    else:
        high_rank = rank1 if order1 > order2 else rank2
        score = _HIGH_CARD_VALUE[high_rank]
        gap = abs(order1 - order2) - 1
        score += _gap_discount(gap)
        if gap in (0, 1) and order1 < _QUEEN and order2 < _QUEEN:
            score += 1.0

    if suit1 == suit2:
        score += 2.0

    return math.ceil(score)
