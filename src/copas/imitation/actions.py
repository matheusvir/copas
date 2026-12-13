"""Discrete action labels shared by PHH preprocessing and the imitation model."""

from enum import StrEnum
from math import isfinite


class PokerAction(StrEnum):
    """The five discrete actions defined by the COPAS game contract."""

    FOLD = "fold"
    CHECK_CALL = "check_call"
    HALF_POT = "half_pot"
    POT = "pot"
    ALL_IN = "all_in"


def action_from_pot_fraction(
    pot_fraction: float,
    *,
    is_all_in: bool = False,
) -> PokerAction:
    """Map a positive bet sizing to the project's discrete action set.

    ``pot_fraction`` must be calculated from the reconstructed state before
    the action. The caller is responsible for applying the agreed PHH sizing
    convention and for detecting whether the player committed their full stack.
    """
    if is_all_in:
        return PokerAction.ALL_IN

    if not isfinite(pot_fraction) or pot_fraction <= 0:
        raise ValueError("pot_fraction must be a finite, positive number")

    if pot_fraction <= 0.4:
        return PokerAction.HALF_POT
    if pot_fraction <= 0.8:
        return PokerAction.POT
    return PokerAction.ALL_IN
