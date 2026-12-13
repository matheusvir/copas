"""Tests for the PHH writer/reader and the hand runner round-trip."""
from collections import deque

import pytest

from bots.common.api import Action, Decision
from bots.common.phh import (
    REQUIRED_FIELDS,
    final_payoffs,
    load_phh,
    validate_required,
    write_phh,
)
from bots.common.runner import play_hand, render_hand_log


class ScriptedBot:
    """Plays a fixed list of actions; verifies each one is legal."""

    def __init__(self, actions, name="scripted"):
        self._actions = deque(actions)
        self.name = name
        self.seen = []

    def decide(self, observation):
        self.seen.append(observation)
        if not self._actions:
            raise AssertionError("scripted bot ran out of actions")
        action = self._actions.popleft()
        observation.check_action(action)
        return Decision(action, f"scripted {self.name}")


def showdown_bots():
    calls = [Action.CHECK_CALL] * 4
    return [
        ScriptedBot(list(calls), "bot0"),
        ScriptedBot(list(calls), "bot1"),
    ]


def test_showdown_hand_roundtrip():
    record = play_hand("42", 1, showdown_bots(), ["bot0", "bot1"])
    assert len(record.decisions) == 8
    assert len(record.payoffs) == 2
    assert record.players == ("bot0", "bot1")

    from pokerkit import HandHistory

    history = validate_required(HandHistory.loads(record.phh_text))
    assert history.players == ["bot0", "bot1"]
    assert history.hand is None
    assert history.winnings is None
    assert final_payoffs(history) == list(record.payoffs)
    assert "??" not in record.phh_text


def test_fold_hand_roundtrip():
    bots = [
        ScriptedBot([Action.FOLD], "bot0"),
        ScriptedBot([Action.HALF_POT], "bot1"),
    ]
    record = play_hand("42", 2, bots, ["bot0", "bot1"])
    assert len(record.decisions) == 2
    assert record.payoffs == (-2, 2)
    from pokerkit import HandHistory

    history = HandHistory.loads(record.phh_text)
    assert final_payoffs(history) == [-2, 2]


def test_required_fields_present():
    record = play_hand("42", 1, showdown_bots(), ["bot0", "bot1"])
    from pokerkit import HandHistory

    history = HandHistory.loads(record.phh_text)
    for name in REQUIRED_FIELDS:
        assert getattr(history, name) is not None
    assert history.variant == "NT"
    assert history.antes == [0, 0]
    assert history.blinds_or_straddles == [1, 2]
    assert history.min_bet == 2
    assert history.starting_stacks == [200, 200]
    assert history.actions


def test_players_follow_seat_order_when_swapped():
    first = play_hand("42", 1, showdown_bots(), ["alpha", "beta"])
    second = play_hand("42", 1, showdown_bots(), ["beta", "alpha"])
    from pokerkit import HandHistory

    assert first.players == ("alpha", "beta")
    assert second.players == ("beta", "alpha")
    assert HandHistory.loads(first.phh_text).players == ["alpha", "beta"]
    assert HandHistory.loads(second.phh_text).players == ["beta", "alpha"]
    # Same cards and actions: swapping names only relabels seats.
    assert first.payoffs == second.payoffs
    assert final_payoffs(HandHistory.loads(first.phh_text)) == list(first.payoffs)


def test_write_phh_is_deterministic(tmp_path):
    record = play_hand("42", 1, showdown_bots(), ["bot0", "bot1"])
    first = tmp_path / "hand-0001.phh"
    second = tmp_path / "copy.phh"
    write_phh(record.phh_text, first)
    write_phh(record.phh_text, second)
    assert first.read_bytes() == second.read_bytes()
    loaded = load_phh(first)
    assert final_payoffs(loaded) == list(record.payoffs)


def test_log_is_deterministic():
    record = play_hand("42", 1, showdown_bots(), ["bot0", "bot1"])
    assert render_hand_log(record) == render_hand_log(record)
    assert "payoffs=" in render_hand_log(record)


def test_runner_is_heads_up_only():
    with pytest.raises(ValueError):
        play_hand("42", 1, [ScriptedBot([], "x")], ["x"])
