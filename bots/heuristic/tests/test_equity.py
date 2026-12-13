"""Monte Carlo equity tests: determinism, isolation and no repeated cards."""
import random

import pytest

from bots.common.api import Action, Observation
from bots.heuristic.equity import (
    equity_seed_text,
    estimate_equity,
    sample_showdown,
)

FULL_MASK = frozenset(Action)
NO_FOLD_MASK = frozenset(
    {Action.CHECK_CALL, Action.HALF_POT, Action.POT, Action.ALL_IN}
)


def flop_obs(
    cards=("As", "Ah"),
    board=("2c", "7d", "9s"),
    to_call=2,
    pot=6,
    mask=None,
):
    if mask is None:
        mask = FULL_MASK if to_call > 0 else NO_FOLD_MASK
    return Observation(
        seat=0,
        n_players=2,
        n_opponents=1,
        own_cards=cards,
        board=board,
        street="flop" if len(board) == 3 else "turn" if len(board) == 4 else "river",
        pot=pot,
        to_call=to_call,
        stacks=(200, 200),
        button_seat=1,
        position=1,
        legal_actions=mask,
    )


def test_equity_in_range_and_deterministic():
    observation = flop_obs()
    first = estimate_equity(observation, simulations=100)
    second = estimate_equity(observation, simulations=100)
    assert 0.0 <= first <= 1.0
    assert first == second


def test_equity_does_not_depend_on_call_order():
    first_obs = flop_obs()
    other_obs = flop_obs(board=("3c", "8d", "Ts"), cards=("Ks", "Kh"))
    baseline = estimate_equity(first_obs, simulations=60)
    estimate_equity(other_obs, simulations=60)
    again = estimate_equity(first_obs, simulations=60)
    assert baseline == again


def test_global_random_is_untouched():
    random.seed(2026)
    expected = [random.random() for _ in range(4)]
    random.seed(2026)
    estimate_equity(flop_obs(), simulations=40)
    actual = [random.random() for _ in range(4)]
    assert actual == expected


def test_sample_showdown_never_repeats_cards():
    observation = flop_obs()
    board, opponents = sample_showdown(observation, random.Random(123))
    assert len(board) == 5
    known = set(observation.own_cards) | set(observation.board)
    # Only the newly drawn cards are unknown; the board prefix is public.
    drawn = set(board[len(observation.board) :])
    for opponent in opponents:
        assert len(opponent) == 2
        drawn.update(opponent)
    assert known & drawn == set()
    assert len(drawn) == (len(board) - len(observation.board)) + 2 * len(
        opponents
    )


def test_royal_flush_has_full_equity():
    observation = flop_obs(cards=("As", "Ks"), board=("Qs", "Js", "Ts"))
    assert estimate_equity(observation, simulations=100) == 1.0


def test_equity_seed_depends_on_state():
    assert equity_seed_text(flop_obs()) == equity_seed_text(flop_obs())
    assert equity_seed_text(flop_obs()) != equity_seed_text(
        flop_obs(board=("3c", "8d", "Ts"))
    )


def test_preflop_equity_rejected():
    observation = Observation(
        seat=0,
        n_players=2,
        n_opponents=1,
        own_cards=("As", "Ah"),
        board=(),
        street="preflop",
        pot=3,
        to_call=1,
        stacks=(200, 199),
        button_seat=1,
        position=1,
        legal_actions=FULL_MASK,
    )
    with pytest.raises(ValueError):
        estimate_equity(observation)
