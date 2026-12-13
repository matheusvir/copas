"""Tests for the seeded random opponent, seat rotation and determinism."""
from dataclasses import fields

from bots.common.api import Action, Decision, Observation
from bots.common.random_bot import RandomBot
from bots.common.runner import (
    log_header,
    play_hand,
    play_match,
    render_match_log,
    write_match,
)


class RecordingBot:
    def __init__(self, inner):
        self.inner = inner
        self.observations = []

    def decide(self, observation):
        self.observations.append(observation)
        return self.inner.decide(observation)


class AlwaysCall:
    def decide(self, observation):
        return Decision(Action.CHECK_CALL, "always call")


def fresh_random_bots(seed):
    return [RandomBot(seed, 0), RandomBot(seed, 1)]


def observation_for(seat, mask):
    return Observation(
        seat=seat,
        n_players=2,
        n_opponents=1,
        own_cards=("As", "Kd"),
        board=(),
        street="preflop",
        pot=3,
        to_call=1,
        stacks=(200, 199),
        button_seat=1,
        position=(seat - 1) % 2,
        legal_actions=mask,
    )


def test_same_seed_same_log_and_phh():
    names = ["A", "B"]
    first = play_match("42", 4, fresh_random_bots("42"), names)
    second = play_match("42", 4, fresh_random_bots("42"), names)
    assert render_match_log(first) == render_match_log(second)
    assert [r.phh_text for r in first.records] == [
        r.phh_text for r in second.records
    ]
    assert [r.payoffs for r in first.records] == [
        r.payoffs for r in second.records
    ]


def test_different_seed_diverges():
    names = ["A", "B"]
    first = play_match("42", 4, fresh_random_bots("42"), names)
    other = play_match("43", 4, fresh_random_bots("43"), names)
    assert render_match_log(first) != render_match_log(other)


def test_same_seed_writes_identical_directory(tmp_path):
    names = ["A", "B"]
    first = play_match("42", 3, fresh_random_bots("42"), names)
    second = play_match("42", 3, fresh_random_bots("42"), names)
    dir_a = write_match(first, tmp_path / "a")
    dir_b = write_match(second, tmp_path / "b")
    files_a = sorted(path.name for path in dir_a.iterdir())
    files_b = sorted(path.name for path in dir_b.iterdir())
    assert files_a == files_b
    assert len(files_a) == 1 + 3  # match.log + one PHH per hand
    assert "hand-0001.phh" in files_a
    for name in files_a:
        assert (dir_a / name).read_bytes() == (dir_b / name).read_bytes()


def test_seats_rotate_and_button_occupant_alternates():
    match = play_match("7", 4, fresh_random_bots("7"), ["A", "B"])
    assert [record.players for record in match.records] == [
        ("A", "B"),
        ("B", "A"),
        ("A", "B"),
        ("B", "A"),
    ]
    assert all(record.button_seat == 1 for record in match.records)
    button_bots = [
        record.players[record.button_seat] for record in match.records
    ]
    assert button_bots == ["B", "A", "B", "A"]


def test_random_bot_seed_is_by_index():
    assert RandomBot("42", 1).seed_text == "42:bot1"
    assert RandomBot("42", 1).seed_text != RandomBot("42", 0).seed_text


def test_random_bot_ignores_seat_and_is_reproducible():
    mask = frozenset(Action)
    seat_zero = observation_for(0, mask)
    seat_one = observation_for(1, mask)
    first = RandomBot("9", 0)
    second = RandomBot("9", 0)
    assert (
        first.decide(seat_zero).action
        == second.decide(seat_one).action
    )
    # A different index produces a different stream over many draws.
    index_zero = RandomBot("9", 0)
    index_one = RandomBot("9", 1)
    stream_zero = [index_zero.decide(seat_zero).action for _ in range(20)]
    stream_one = [index_one.decide(seat_zero).action for _ in range(20)]
    assert stream_zero != stream_one


def test_random_decisions_are_explained_without_equity():
    match = play_match("5", 2, fresh_random_bots("5"), ["A", "B"])
    decisions = [
        decision
        for record in match.records
        for decision in record.decisions
    ]
    assert decisions
    for decision in decisions:
        assert decision.reason == "uniform random"
        assert decision.equity is None
        assert decision.pot_odds is None


def test_no_leak_in_real_state():
    bots = [
        RecordingBot(AlwaysCall()),
        RecordingBot(AlwaysCall()),
    ]
    play_hand("5", 0, bots, ["A", "B"])
    small_blind_obs = bots[1].observations[0]
    big_blind_obs = bots[0].observations[0]
    assert len(small_blind_obs.own_cards) == 2
    assert len(big_blind_obs.own_cards) == 2
    assert set(small_blind_obs.own_cards) & set(big_blind_obs.own_cards) == set()
    names = {field.name for field in fields(Observation)}
    for observation in bots[0].observations + bots[1].observations:
        assert "deck" not in names
        assert "history" not in names
        assert set(observation.own_cards) & set(observation.board) == set()


def test_log_header_has_versions():
    header = log_header("42", 4)
    assert "seed=42" in header
    assert "hands=4" in header
    assert "python=" in header
    assert "pokerkit=0.7.8" in header
    assert "eval7=0.1.11" in header
