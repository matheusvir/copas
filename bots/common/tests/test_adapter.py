"""Tests for the PokerKit adapter: observations, mask, sizing and actions."""
import pytest
from pokerkit import NoLimitTexasHoldem

from bots.common.adapter import (
    apply_action,
    cumulative_raise_target,
    derive_button_seat,
    legal_actions,
    pot_odds,
    street_raise_target,
    to_observation,
)
from bots.common.api import Action
from bots.common.runner import AUTOMATIONS


def fresh_state():
    game = NoLimitTexasHoldem(AUTOMATIONS, True, (0, 0), (1, 2), 2)
    state = game(200, 2)
    state.deal_hole("AcAd")  # seat 0 (big blind)
    state.deal_hole("KcKd")  # seat 1 (small blind / button)
    return game, state


def to_flop(state):
    state.check_or_call()  # SB calls
    state.check_or_call()  # BB checks
    state.burn_card(list(state.get_dealable_cards())[0])
    state.deal_board("Qh7s2c")
    return state


class TestObservation:
    def test_preflop_observation(self):
        _, state = fresh_state()
        obs = to_observation(state, 1, button_seat=1)
        assert obs.seat == 1
        assert obs.n_players == 2
        assert obs.n_opponents == 1
        assert obs.own_cards == ("Kc", "Kd")
        assert obs.board == ()
        assert obs.street == "preflop"
        assert obs.pot == 3
        assert obs.to_call == 1
        assert obs.stacks == (198, 199)
        assert obs.button_seat == 1
        assert obs.position == 0

    def test_button_derivation_heads_up(self):
        _, state = fresh_state()
        assert derive_button_seat(state) == 1

    def test_pot_includes_street_bets(self):
        _, state = fresh_state()
        state.check_or_call()  # SB completes to 2
        obs = to_observation(state, 0, button_seat=1)
        assert obs.pot == 4
        assert obs.to_call == 0
        assert obs.street == "preflop"

    def test_flop_observation(self):
        _, state = fresh_state()
        to_flop(state)
        obs = to_observation(state, 0, button_seat=1)
        assert obs.street == "flop"
        assert obs.board == ("Qh", "7s", "2c")
        assert obs.pot == 4


class TestMask:
    def test_preflop_all_five_actions(self):
        _, state = fresh_state()
        assert legal_actions(state) == frozenset(Action)

    def test_big_blind_after_completion_has_no_fold(self):
        _, state = fresh_state()
        state.check_or_call()
        mask = legal_actions(state)
        assert Action.FOLD not in mask
        assert Action.CHECK_CALL in mask
        assert {Action.HALF_POT, Action.POT, Action.ALL_IN} <= mask

    def test_mask_is_valid_observation(self):
        _, state = fresh_state()
        obs = to_observation(state, state.actor_index, button_seat=1)
        assert Action.CHECK_CALL in obs.legal_actions


class TestPotOddsAndSizing:
    def test_pot_odds_cases(self):
        assert pot_odds(2, 6) == pytest.approx(0.25)
        assert pot_odds(10, 20) == pytest.approx(1 / 3)
        assert pot_odds(0, 7) == 0.0
        with pytest.raises(ValueError):
            pot_odds(-1, 7)

    def test_preflop_sizing_numbers(self):
        _, state = fresh_state()
        assert cumulative_raise_target(state, 0.5) == 4
        assert cumulative_raise_target(state, 1.0) == 6
        assert street_raise_target(state, 0.5, 1) == 4
        assert street_raise_target(state, 1.0, 1) == 6

    def test_flop_sizing_conversion(self):
        _, state = fresh_state()
        to_flop(state)  # contributions 2/2, pot 4
        state.check_or_call()  # BB checks
        state.complete_bet_or_raise_to(2)  # SB bets 2, pot 6
        assert state.total_pot_amount == 6
        assert state.checking_or_calling_amount == 2
        assert cumulative_raise_target(state, 0.5) == 8
        assert street_raise_target(state, 0.5, 0) == 6


class TestActions:
    def _apply(self, action):
        _, state = fresh_state()
        obs = to_observation(state, state.actor_index, button_seat=1)
        apply_action(state, action, obs)
        return state

    def test_fold_ends_hand(self):
        state = self._apply(Action.FOLD)
        assert state.status is False
        assert state.statuses[1] is False

    def test_check_call(self):
        state = self._apply(Action.CHECK_CALL)
        assert state.bets == [2, 2]

    def test_half_pot(self):
        state = self._apply(Action.HALF_POT)
        assert state.bets[1] == 4

    def test_pot(self):
        state = self._apply(Action.POT)
        assert state.bets[1] == 6

    def test_all_in(self):
        state = self._apply(Action.ALL_IN)
        assert state.stacks[1] == 0
        assert state.bets[1] == 200

    def test_illegal_action_rejected(self):
        from bots.common.api import IllegalActionError

        _, state = fresh_state()
        state.check_or_call()  # BB has no fold available
        obs = to_observation(state, 0, button_seat=1)
        with pytest.raises(IllegalActionError):
            apply_action(state, Action.FOLD, obs)
