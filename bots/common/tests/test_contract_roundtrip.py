"""End-to-end contract evidence: determinism and PHH round-trip.

These tests are the automated counterpart of the repro evidence: a fixed seed
must reproduce the same log and the same PHH bytes, every written PHH must
replay to the recorded payoffs and every decision must be legal and explained.
"""
from __future__ import annotations

import pytest
from pokerkit import HandHistory

from bots.common.api import Action
from bots.common.phh import final_payoffs, load_phh
from bots.common.random_bot import RandomBot
from bots.common.runner import play_match, render_match_log, write_match
from bots.heuristic.scripts.repro_vs_random import main as repro_main


def random_pair(seed: str) -> list[RandomBot]:
    return [RandomBot(seed, 0), RandomBot(seed, 1)]


def test_same_seed_repeats_log_and_phh():
    first = play_match("42", 20, random_pair("42"), ["A", "B"])
    second = play_match("42", 20, random_pair("42"), ["A", "B"])
    assert render_match_log(first) == render_match_log(second)
    assert [record.phh_text for record in first.records] == [
        record.phh_text for record in second.records
    ]


def test_every_phh_replays_to_recorded_payoffs(tmp_path):
    match = play_match("42", 20, random_pair("42"), ["A", "B"])
    directory = write_match(match, tmp_path / "match")
    assert len(match.records) == 20
    for record in match.records:
        path = directory / f"hand-{record.hand_no + 1:04d}.phh"
        loaded = load_phh(path)
        assert final_payoffs(loaded) == list(record.payoffs)
        assert loaded.hand is None
        assert loaded.winnings is None
        assert loaded.players == list(record.players)


def test_hu_button_is_the_small_blind():
    match = play_match("7", 2, random_pair("7"), ["A", "B"])
    for record in match.records:
        history = HandHistory.loads(record.phh_text)
        # PHH keeps the physical blinds and the button on the small blind seat.
        assert history.blinds_or_straddles == [1, 2]
        assert record.button_seat == 1


def test_every_decision_is_legal_and_explained():
    match = play_match("11", 20, random_pair("11"), ["A", "B"])
    decisions = [
        decision for record in match.records for decision in record.decisions
    ]
    assert decisions
    for decision in decisions:
        assert decision.action in {action.value for action in Action}
        assert decision.reason
        if decision.reason == "uniform random":
            assert decision.equity is None
            assert decision.pot_odds is None


def test_repro_script_writes_log_phh_and_summary(tmp_path, capsys):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    argv = ["--seed", "42", "--hands", "5"]
    assert repro_main(argv + ["--out", str(out_a)]) == 0
    assert repro_main(argv + ["--out", str(out_b)]) == 0

    expected = sorted(
        ["match.log"] + [f"hand-{hand_no:04d}.phh" for hand_no in range(1, 6)]
    )
    assert sorted(path.name for path in out_a.iterdir()) == expected
    for name in expected:
        assert (out_a / name).read_bytes() == (out_b / name).read_bytes()

    printed = capsys.readouterr().out
    assert "seed=42 hands=5" in printed
    assert "summary: seed=42 hands=5" in printed
    assert "heuristic: net=" in printed
    assert "random: net=" in printed


def test_illegal_scripted_action_surfaces():
    from bots.common.api import Decision, IllegalActionError

    class AlwaysFold:
        def decide(self, observation):
            return Decision(Action.FOLD, "always fold")

    class CallFirst:
        def __init__(self):
            self.called = False

        def decide(self, observation):
            if not self.called:
                self.called = True
                return Decision(Action.CHECK_CALL, "complete the blind")
            return Decision(Action.CHECK_CALL, "check")

    # After the small blind completes, the big blind faces no bet and must not
    # fold; the runner must reject the illegal decision instead of applying it.
    with pytest.raises(IllegalActionError):
        play_match("3", 1, [AlwaysFold(), CallFirst()], ["bad", "ok"])
