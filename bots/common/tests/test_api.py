"""Tests for the BotAPI v0 contract (docs/PLAN.md 3.1.1)."""
from dataclasses import fields

import pytest

from bots.common.api import (
    Action,
    Bot,
    Decision,
    IllegalActionError,
    Observation,
)

ALL_ACTIONS = frozenset(Action)


def make_observation(**overrides):
    """Build a valid heads-up observation, overriding individual fields."""
    params = dict(
        seat=0,
        n_players=2,
        n_opponents=1,
        own_cards=("As", "Kd"),
        board=(),
        street="preflop",
        pot=3,
        to_call=1,
        stacks=(200, 199),
        button_seat=1,
        position=(0 - 1) % 2,
        legal_actions=frozenset({Action.FOLD, Action.CHECK_CALL, Action.HALF_POT}),
    )
    params.update(overrides)
    return Observation(**params)


class TestActions:
    def test_five_actions_and_values(self):
        assert [a.value for a in Action] == [
            "fold",
            "check_call",
            "half_pot",
            "pot",
            "all_in",
        ]
        assert Action("check_call") is Action.CHECK_CALL

    def test_decision_requires_action_enum(self):
        with pytest.raises(ValueError):
            Decision(action="fold", reason="x")  # type: ignore[arg-type]

    def test_decision_accepts_optional_equity_and_pot_odds(self):
        d = Decision(Action.CHECK_CALL, "chen=8 open")
        assert d.equity is None and d.pot_odds is None


class TestObservationPlayers:
    @pytest.mark.parametrize("n_players", [2, 3, 4, 5, 6])
    def test_valid_player_counts(self, n_players):
        obs = make_observation(
            n_players=n_players,
            n_opponents=n_players - 1,
            stacks=tuple(200 for _ in range(n_players)),
            button_seat=0,
            seat=0,
            position=0,
        )
        assert obs.n_players == n_players

    @pytest.mark.parametrize("n_players", [1, 7])
    def test_invalid_player_counts(self, n_players):
        with pytest.raises(ValueError):
            make_observation(
                n_players=n_players,
                n_opponents=max(1, n_players - 1),
                stacks=tuple(200 for _ in range(max(1, n_players))),
                button_seat=0,
                seat=0,
                position=0,
            )

    def test_seat_out_of_range(self):
        with pytest.raises(ValueError):
            make_observation(seat=2, position=0)

    def test_invalid_n_opponents(self):
        with pytest.raises(ValueError):
            make_observation(n_opponents=0)
        with pytest.raises(ValueError):
            make_observation(n_opponents=2)

    def test_stacks_length_must_match_players(self):
        with pytest.raises(ValueError):
            make_observation(stacks=(200,))

    def test_button_seat_out_of_range(self):
        with pytest.raises(ValueError):
            make_observation(button_seat=2)

    def test_position_incoherent_with_button(self):
        with pytest.raises(ValueError):
            make_observation(position=0)  # seat 0, button 1 -> position must be 1


class TestObservationBoard:
    def test_preflop_empty_board(self):
        assert make_observation(board=(), street="preflop").board == ()

    @pytest.mark.parametrize("n_board", [1, 2, 6])
    def test_preflop_wrong_board_size(self, n_board):
        board = ("2c", "3c", "4c", "5c", "6c", "7c")[:n_board]
        with pytest.raises(ValueError):
            make_observation(board=board, street="preflop")

    def test_flop_turn_river_sizes(self):
        flop = ("2c", "7h", "Ts")
        turn = flop + ("9d",)
        river = turn + ("Jh",)
        assert make_observation(board=flop, street="flop").street == "flop"
        assert make_observation(board=turn, street="turn").street == "turn"
        assert make_observation(board=river, street="river").street == "river"

    def test_board_incoherent_with_street(self):
        with pytest.raises(ValueError):
            make_observation(board=("2c", "3c", "4c", "5c"), street="flop")
        with pytest.raises(ValueError):
            make_observation(board=("2c", "3c", "4c"), street="turn")
        with pytest.raises(ValueError):
            make_observation(board=("2c", "3c", "4c", "5c"), street="river")

    def test_invalid_street(self):
        with pytest.raises(ValueError):
            make_observation(street="showdown")


class TestObservationCards:
    @pytest.mark.parametrize("cards", [("As",), ("As", "Kd", "Qh")])
    def test_own_cards_exactly_two(self, cards):
        with pytest.raises(ValueError):
            make_observation(own_cards=cards)

    @pytest.mark.parametrize("bad", ["Zz", "As ", "1s", "Asd"])
    def test_invalid_card(self, bad):
        with pytest.raises(ValueError):
            make_observation(own_cards=("Ah", bad))

    def test_duplicate_card_across_hand_and_board(self):
        with pytest.raises(ValueError):
            make_observation(own_cards=("As", "As"))
        with pytest.raises(ValueError):
            make_observation(
                own_cards=("As", "Kd"),
                board=("As", "7h", "Ts"),
                street="flop",
            )
        with pytest.raises(ValueError):
            make_observation(
                board=("2c", "2c", "Ts"), street="flop"
            )


class TestObservationMask:
    def test_check_call_always_required(self):
        with pytest.raises(ValueError):
            make_observation(legal_actions=frozenset({Action.FOLD}))

    def test_empty_mask_rejected(self):
        with pytest.raises(ValueError):
            make_observation(legal_actions=frozenset())

    def test_fold_rejected_when_check_is_free(self):
        with pytest.raises(ValueError):
            make_observation(
                to_call=0,
                legal_actions=frozenset({Action.CHECK_CALL, Action.FOLD}),
            )

    def test_fold_allowed_when_to_call_positive(self):
        obs = make_observation(
            to_call=2,
            legal_actions=frozenset({Action.FOLD, Action.CHECK_CALL}),
        )
        assert Action.FOLD in obs.legal_actions

    def test_action_outside_mask_raises_illegal(self):
        obs = make_observation(
            legal_actions=frozenset({Action.CHECK_CALL, Action.ALL_IN})
        )
        assert obs.check_action(Action.CHECK_CALL) is Action.CHECK_CALL
        with pytest.raises(IllegalActionError):
            obs.check_action(Action.POT)
        assert issubclass(IllegalActionError, ValueError)


class TestObservationNumbers:
    def test_negative_pot_or_to_call(self):
        with pytest.raises(ValueError):
            make_observation(pot=-1)
        with pytest.raises(ValueError):
            make_observation(to_call=-1)

    def test_negative_stack(self):
        with pytest.raises(ValueError):
            make_observation(stacks=(200, -1))


class TestDecision:
    def test_empty_reason_rejected(self):
        with pytest.raises(ValueError):
            Decision(Action.FOLD, "")

    def test_whitespace_reason_rejected(self):
        with pytest.raises(ValueError):
            Decision(Action.FOLD, "   ")

    @pytest.mark.parametrize("value", [-0.01, 1.01])
    def test_equity_out_of_range(self, value):
        with pytest.raises(ValueError):
            Decision(Action.CHECK_CALL, "x", equity=value)

    @pytest.mark.parametrize("value", [-0.01, 1.01])
    def test_pot_odds_out_of_range(self, value):
        with pytest.raises(ValueError):
            Decision(Action.CHECK_CALL, "x", pot_odds=value)

    def test_bounds_inclusive(self):
        d = Decision(Action.CHECK_CALL, "x", equity=0.0, pot_odds=1.0)
        assert d.equity == 0.0 and d.pot_odds == 1.0


class TestNoLeak:
    def test_observation_exposes_no_deck_or_foreign_cards(self):
        expected = {
            "seat",
            "n_players",
            "n_opponents",
            "own_cards",
            "board",
            "street",
            "pot",
            "to_call",
            "stacks",
            "button_seat",
            "position",
            "legal_actions",
        }
        names = {f.name for f in fields(Observation)}
        assert names == expected
        assert "deck" not in names
        assert not any("hole" in n for n in names)

    def test_seat_only_sees_own_cards(self):
        hero = make_observation(own_cards=("As", "Kd"))
        villain = make_observation(own_cards=("Qh", "Jc"))
        assert hero.own_cards == ("As", "Kd")
        assert set(hero.own_cards) & set(villain.own_cards) == set()


def test_bot_protocol_shape():
    assert hasattr(Bot, "decide")
