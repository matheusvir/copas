from pathlib import Path
from decimal import Decimal
from types import SimpleNamespace

from copas.imitation.actions import PokerAction
from copas.imitation.features import FEATURE_SIZE
from copas.imitation.phh import _parse_action, examples_from_phh


PHH = (Path(__file__).parent / "fixtures" / "three_player.phh").read_text()


def test_examples_use_pre_action_states_and_known_private_cards() -> None:
    examples = list(examples_from_phh(PHH, hand_id="fixture"))

    assert len(examples) == 6
    assert [example.label for example in examples] == [
        PokerAction.CHECK_CALL,
        PokerAction.CHECK_CALL,
        PokerAction.CHECK_CALL,
        PokerAction.POT,
        PokerAction.CHECK_CALL,
        PokerAction.FOLD,
    ]
    assert all(len(example.features) == FEATURE_SIZE for example in examples)
    assert [example.street for example in examples] == [0, 0, 0, 1, 1, 1]
    assert all(example.player_count == 3 for example in examples)
    assert all(example.hand_id == "fixture" for example in examples)
    assert [example.actor_index for example in examples] == [2, 0, 1, 0, 1, 2]
    assert [example.action_text for example in examples] == [
        "p3 cc",
        "p1 cc",
        "p2 cc",
        "p1 cbr 5000",
        "p2 cc",
        "p3 f",
    ]
    assert all(example.source_kind == "observed_phh" for example in examples)


def test_synthetic_source_provenance_is_preserved() -> None:
    examples = list(
        examples_from_phh(
            PHH,
            source_kind="synthetic_policy_pool",
        )
    )

    assert examples
    assert {example.source_kind for example in examples} == {"synthetic_policy_pool"}


def test_recent_action_encoding_is_empty_before_first_decision() -> None:
    first = next(examples_from_phh(PHH))
    history_start = FEATURE_SIZE - 8 * 11

    assert first.features[history_start:] == (0.0,) * (8 * 11)


def test_hidden_private_cards_skip_only_that_players_sample() -> None:
    phh = PHH.replace("p3 7h6h", "p3 ????")
    examples = list(examples_from_phh(phh))

    assert len(examples) == 4
    assert all(example.label is not PokerAction.FOLD for example in examples)


def test_short_stack_raise_is_labeled_all_in_before_size_thresholds() -> None:
    state = SimpleNamespace(
        player_count=2,
        bets=[0, 0],
        stacks=[100, 1000],
        total_pot_amount=1000,
    )

    assert _parse_action("p1 cbr 100", state) == (0, PokerAction.ALL_IN)


def test_unusable_raise_size_falls_back_to_check_call() -> None:
    state = SimpleNamespace(
        player_count=2,
        bets=[100, 0],
        stacks=[1000, 1000],
        total_pot_amount=1000,
    )

    assert _parse_action("p1 cbr 100", state) == (0, PokerAction.CHECK_CALL)


def test_decimal_chip_amounts_are_supported() -> None:
    state = SimpleNamespace(
        player_count=2,
        bets=[Decimal("0"), Decimal("0")],
        stacks=[Decimal("1000"), Decimal("1000")],
        total_pot_amount=Decimal("1000"),
    )

    assert _parse_action("p1 cbr 100.5", state) == (0, PokerAction.HALF_POT)
