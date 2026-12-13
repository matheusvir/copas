"""PokerKit table creation for the project's supported player counts."""

from collections.abc import Sequence

from pokerkit import Automation, Mode, NoLimitTexasHoldem, State

MIN_PLAYERS = 2
MAX_PLAYERS = 6
SMALL_BLIND = 1
BIG_BLIND = 2
STARTING_STACK_BIG_BLINDS = 100

_AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.CARD_BURNING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)


def create_game(*, ante: int = 0) -> NoLimitTexasHoldem:
    """Create the configured game rules shared by all supported table sizes."""
    if ante < 0:
        raise ValueError("ante must be non-negative")

    return NoLimitTexasHoldem(
        _AUTOMATIONS,
        True,
        ante,
        (SMALL_BLIND, BIG_BLIND),
        BIG_BLIND,
        mode=Mode.CASH_GAME,
    )


def create_table(
    player_count: int,
    *,
    starting_stacks: Sequence[int] | None = None,
    ante: int = 0,
) -> State:
    """Create an initialized 100-BB cash table for 2–6 players.

    Hole cards are left for the caller to deal so the backend can keep private
    cards hidden from other seats.
    """
    if not MIN_PLAYERS <= player_count <= MAX_PLAYERS:
        raise ValueError("player_count must be between 2 and 6")

    stacks = (
        tuple(starting_stacks)
        if starting_stacks is not None
        else (BIG_BLIND * STARTING_STACK_BIG_BLINDS,) * player_count
    )
    if len(stacks) != player_count:
        raise ValueError("starting_stacks length must equal player_count")
    if any(stack <= 0 for stack in stacks):
        raise ValueError("every player must start with a positive stack")

    return create_game(ante=ante)(stacks, player_count)
