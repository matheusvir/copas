"""Pre-flop policy tests: ranges, raise detection, fallback and frequency."""
import json

import pytest
from pokerkit import NoLimitTexasHoldem

from bots.common.adapter import to_observation
from bots.common.api import Action, Observation
from bots.common.runner import AUTOMATIONS
from bots.heuristic.chen import chen_score
from bots.heuristic.config import DEFAULT_PATH, load_config
from bots.heuristic.policy import (
    has_raise,
    legalize,
    preflop_decision,
    preflop_range,
)

FULL_MASK = frozenset(Action)
NO_FOLD_MASK = frozenset(
    {Action.CHECK_CALL, Action.HALF_POT, Action.POT, Action.ALL_IN}
)


def obs(cards, position=0, to_call=1, mask=None):
    """Synthetic heads-up pre-flop observation."""
    if mask is None:
        mask = FULL_MASK if to_call > 0 else NO_FOLD_MASK
    return Observation(
        seat=(position + 1) % 2,
        n_players=2,
        n_opponents=1,
        own_cards=cards,
        board=(),
        street="preflop",
        pot=3,
        to_call=to_call,
        stacks=(200, 199),
        button_seat=1,
        position=position,
        legal_actions=mask,
    )


def fresh_state():
    game = NoLimitTexasHoldem(AUTOMATIONS, True, (0, 0), (1, 2), 2)
    state = game(200, 2)
    state.deal_hole("AcAd")  # seat 0
    state.deal_hole("KcKd")  # seat 1
    return state


class TestRaiseDetection:
    def test_small_blind_first_action_has_no_raise(self):
        state = fresh_state()
        observation = to_observation(state, 1, button_seat=1)
        assert observation.to_call == 1
        assert has_raise(observation) is False

    def test_big_blind_after_completion_has_no_raise(self):
        state = fresh_state()
        state.check_or_call()
        observation = to_observation(state, 0, button_seat=1)
        assert observation.to_call == 0
        assert has_raise(observation) is False

    def test_big_blind_after_raise_has_raise(self):
        state = fresh_state()
        state.complete_bet_or_raise_to(4)
        observation = to_observation(state, 0, button_seat=1)
        assert observation.to_call == 2
        assert has_raise(observation) is True

    def test_small_blind_after_reraise_has_raise(self):
        state = fresh_state()
        state.complete_bet_or_raise_to(4)  # small blind raises
        state.complete_bet_or_raise_to(7)  # big blind re-raises
        observation = to_observation(state, 1, button_seat=1)
        assert observation.to_call == 3
        assert has_raise(observation) is True


class TestButtonRanges:
    @pytest.mark.parametrize(
        "cards,expected",
        [
            (("Js", "8s"), Action.FOLD),  # chen 6
            (("Js", "9s"), Action.HALF_POT),  # chen 8
            (("As", "5s"), Action.HALF_POT),  # chen 7
            (("As", "Ah"), Action.POT),  # chen 20
        ],
    )
    def test_button_without_raise(self, cards, expected):
        decision = preflop_decision(obs(cards, position=0, to_call=1))
        assert decision.action is expected
        assert decision.reason.startswith("chen=")


class TestBigBlindRanges:
    @pytest.mark.parametrize(
        "cards,expected",
        [
            (("Js", "9s"), Action.CHECK_CALL),  # chen 8
            (("As", "Qs"), Action.CHECK_CALL),  # chen 11
            (("Qs", "Qh"), Action.HALF_POT),  # chen 14
            (("As", "Ah"), Action.POT),  # chen 20
        ],
    )
    def test_big_blind_without_raise(self, cards, expected):
        decision = preflop_decision(obs(cards, position=1, to_call=0))
        assert decision.action is expected


class TestFacingRaiseRanges:
    @pytest.mark.parametrize(
        "cards,expected",
        [
            (("Js", "9s"), Action.FOLD),  # chen 8
            (("As", "Js"), Action.CHECK_CALL),  # chen 10
            (("As", "Ks"), Action.HALF_POT),  # chen 12
            (("Ks", "Kh"), Action.POT),  # chen 16
        ],
    )
    def test_facing_raise(self, cards, expected):
        decision = preflop_decision(obs(cards, position=1, to_call=2))
        assert decision.action is expected


def test_frequency_at_least_40_of_169_open_on_button():
    ranks = "23456789TJQKA"
    hands = []
    for low_index, low_rank in enumerate(ranks):
        for high_index in range(low_index, len(ranks)):
            high_rank = ranks[high_index]
            if low_index == high_index:
                hands.append((high_rank + "s", high_rank + "h"))
            else:
                hands.append((high_rank + "s", low_rank + "s"))
                hands.append((high_rank + "s", low_rank + "h"))
    assert len(hands) == 169
    opens = sum(
        1
        for cards in hands
        if preflop_decision(obs(cards, position=0, to_call=1)).action
        is not Action.FOLD
    )
    assert opens >= 40


class TestPreflopDecision:
    def test_no_equity_or_pot_odds_and_chen_reason(self):
        decision = preflop_decision(obs(("As", "Ks"), position=0, to_call=1))
        assert decision.equity is None
        assert decision.pot_odds is None
        assert decision.reason.startswith("chen=")

    def test_fallback_to_check_call_when_fold_missing(self):
        decision = preflop_decision(
            obs(("Js", "8s"), position=1, to_call=0)
        )
        assert decision.action is Action.CHECK_CALL

    def test_fallback_to_check_call_when_raise_missing(self):
        mask = frozenset({Action.FOLD, Action.CHECK_CALL})
        decision = preflop_decision(
            obs(("As", "Ks"), position=1, to_call=2, mask=mask)
        )
        assert decision.action is Action.CHECK_CALL

    def test_all_returned_actions_are_legal(self):
        for cards in [("As", "Ah"), ("Js", "8s"), ("7s", "2h")]:
            for position, to_call in [(0, 1), (1, 0), (1, 2)]:
                observation = obs(cards, position=position, to_call=to_call)
                decision = preflop_decision(observation)
                assert decision.action in observation.legal_actions

    def test_rejects_postflop_observation(self):
        observation = Observation(
            seat=1,
            n_players=2,
            n_opponents=1,
            own_cards=("As", "Ks"),
            board=("2c", "7h", "Ts"),
            street="flop",
            pot=4,
            to_call=0,
            stacks=(200, 200),
            button_seat=1,
            position=0,
            legal_actions=NO_FOLD_MASK,
        )
        with pytest.raises(ValueError):
            preflop_decision(observation)


class TestConfig:
    def test_default_values(self):
        config = load_config()
        assert config.version == "v1"
        assert config.open_raise_at == 7
        assert config.call_raise_at == 10
        assert config.reraise_at == 12
        assert config.premium_at == 16
        assert config.bb_raise_at == 12

    def test_wrong_version_rejected(self, tmp_path):
        data = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))
        data["version"] = "v2"
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_invalid_value_rejected(self, tmp_path):
        data = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))
        data["preflop"]["open_raise_at"] = 0
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_incoherent_thresholds_rejected(self, tmp_path):
        data = json.loads(DEFAULT_PATH.read_text(encoding="utf-8"))
        data["preflop"]["reraise_at"] = 99
        path = tmp_path / "bad.json"
        path.write_text(json.dumps(data), encoding="utf-8")
        with pytest.raises(ValueError):
            load_config(path)

    def test_legalize_prefers_check_call(self):
        assert legalize(Action.POT, frozenset({Action.CHECK_CALL})) is Action.CHECK_CALL
