"""Tests for the seeded deck and card helpers."""
import random

import pytest

from bots.common.cards import STANDARD_DECK, Deck, validate_card
from bots.common.seeding import deck_seed_text, derive_seed


def test_standard_deck_is_52_unique_cards():
    assert len(STANDARD_DECK) == 52
    assert len(set(STANDARD_DECK)) == 52
    assert all(validate_card(card) == card for card in STANDARD_DECK)


def test_invalid_cards_rejected():
    for card in ["", "A", "Asd", "Zz", "as", "1s", None]:
        with pytest.raises(ValueError):
            validate_card(card)


def test_same_seed_same_deck_and_different_seed_differs():
    a = Deck(deck_seed_text("42", 1)).remaining
    b = Deck(deck_seed_text("42", 1)).remaining
    c = Deck(deck_seed_text("42", 2)).remaining
    assert a == b
    assert a != c


def test_draw_never_repeats_and_consumes():
    deck = Deck("42:deck:7")
    drawn = deck.draw(10)
    assert len(drawn) == 10
    assert len(set(drawn)) == 10
    assert len(deck) == 42
    assert not set(drawn) & set(deck.remaining)
    with pytest.raises(ValueError):
        deck.draw(43)


def test_derive_seed_is_stable_and_positive():
    assert derive_seed("42:deck:1") == derive_seed("42:deck:1")
    assert derive_seed("42:deck:1") != derive_seed("42:deck:2")
    assert derive_seed("x") >= 0


def test_global_random_is_untouched():
    random.seed(1234)
    expected = [random.random() for _ in range(3)]
    random.seed(1234)
    Deck("any:seed")
    actual = [random.random() for _ in range(3)]
    assert actual == expected
