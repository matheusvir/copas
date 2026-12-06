import pytest

from copas.imitation.actions import PokerAction, action_from_pot_fraction


@pytest.mark.parametrize(
    ("pot_fraction", "expected"),
    [
        (0.01, PokerAction.HALF_POT),
        (0.4, PokerAction.HALF_POT),
        (0.400001, PokerAction.POT),
        (0.8, PokerAction.POT),
        (0.800001, PokerAction.ALL_IN),
        (1.5, PokerAction.ALL_IN),
    ],
)
def test_action_from_pot_fraction_uses_project_thresholds(
    pot_fraction: float,
    expected: PokerAction,
) -> None:
    assert action_from_pot_fraction(pot_fraction) is expected


def test_short_stack_all_in_takes_precedence_over_sizing_threshold() -> None:
    assert (
        action_from_pot_fraction(0.1, is_all_in=True)
        is PokerAction.ALL_IN
    )


@pytest.mark.parametrize("pot_fraction", [0, -0.1, float("nan"), float("inf")])
def test_action_from_pot_fraction_rejects_invalid_sizing(
    pot_fraction: float,
) -> None:
    with pytest.raises(ValueError):
        action_from_pot_fraction(pot_fraction)
