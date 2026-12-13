"""Translate between PokerKit states and the BotAPI v0.

Only this module (and the runner/PHH helpers) touch PokerKit; bots never
import it. The adapter owns the legal-action mask, the pot-odds arithmetic and
the cumulative-to-street sizing conversion.
"""
from __future__ import annotations

from bots.common.api import Action, IllegalActionError, Observation

STREETS = ("preflop", "flop", "turn", "river")

# Actions that use a fraction of the pot: half pot and full pot.
_FRACTIONAL_ACTIONS = ((Action.HALF_POT, 0.5), (Action.POT, 1.0))


def _player_count(state) -> int:
    return state.player_count


def _contributions(state) -> tuple[int, ...]:
    """Total chips each player has put in during the whole hand."""
    return tuple(
        state.starting_stacks[index] - state.stacks[index]
        for index in range(_player_count(state))
    )


def pot_odds(to_call: int, pot: int) -> float:
    """``to_call / (pot + to_call)``; zero when there is nothing to call."""
    if to_call < 0 or pot < 0:
        raise ValueError("to_call and pot must be non-negative")
    if to_call == 0:
        return 0.0
    return to_call / (pot + to_call)


def cumulative_raise_target(state, fraction: float) -> int:
    """Cumulative target: ``max_spent + fraction * pot_after_call``.

    Fractions are 0.5 or 1.0; the half-pot increment is floored to keep chips
    integral and deterministic.
    """
    if fraction not in (0.5, 1.0):
        raise ValueError(f"unsupported raise fraction: {fraction!r}")
    contributions = _contributions(state)
    max_spent = max(contributions) if contributions else 0
    pot_after_call = state.total_pot_amount + state.checking_or_calling_amount
    increment = pot_after_call // 2 if fraction == 0.5 else pot_after_call
    return max_spent + increment


def street_raise_target(state, fraction: float, seat: int | None = None) -> int:
    """Convert the cumulative target into this street's bet-to amount."""
    if seat is None:
        seat = state.actor_index
    if seat is None:
        raise ValueError("no acting seat")
    contribution = _contributions(state)[seat]
    return cumulative_raise_target(state, fraction) - (
        contribution - state.bets[seat]
    )


def derive_button_seat(state) -> int:
    """Heads-up button: the seat that posted the small blind."""
    if _player_count(state) != 2:
        raise ValueError("button derivation is heads-up only in v0")
    return min(
        range(2),
        key=state.get_effective_blind_or_straddle,
    )


def street_name(state) -> str:
    index = state.street_index
    if not (0 <= index < len(STREETS)):
        raise ValueError(f"invalid street index: {index!r}")
    return STREETS[index]


def legal_actions(state, seat: int | None = None) -> frozenset[Action]:
    """The legal action mask for the acting seat."""
    if seat is None:
        seat = state.actor_index
    actions = {Action.CHECK_CALL}
    if state.can_fold():
        actions.add(Action.FOLD)
    if state.can_complete_bet_or_raise_to():
        minimum = state.min_completion_betting_or_raising_to_amount
        maximum = state.max_completion_betting_or_raising_to_amount
        if maximum is None or maximum < minimum:
            return frozenset(actions)
        actions.add(Action.ALL_IN)
        for action, fraction in _FRACTIONAL_ACTIONS:
            target = street_raise_target(state, fraction, seat)
            if minimum <= target < maximum:
                actions.add(action)
    return frozenset(actions)


def to_observation(state, seat: int, button_seat: int | None = None) -> Observation:
    """Build the public :class:`Observation` for ``seat``."""
    if seat != state.actor_index:
        raise ValueError(
            f"seat {seat!r} is not the acting player ({state.actor_index!r})"
        )
    if button_seat is None:
        button_seat = derive_button_seat(state)
    n_players = _player_count(state)
    n_opponents = sum(
        1
        for index in range(n_players)
        if index != seat and state.statuses[index]
    )
    return Observation(
        seat=seat,
        n_players=n_players,
        n_opponents=n_opponents,
        own_cards=tuple(repr(card) for card in state.hole_cards[seat]),
        board=tuple(repr(card) for card in state.get_board_cards(0)),
        street=street_name(state),
        pot=state.total_pot_amount,
        to_call=state.checking_or_calling_amount,
        stacks=tuple(state.stacks),
        button_seat=button_seat,
        position=(seat - button_seat) % n_players,
        legal_actions=legal_actions(state, seat),
    )


def apply_action(state, action: Action, observation: Observation | None = None):
    """Apply a BotAPI action to the PokerKit state and return the operation."""
    if observation is not None:
        observation.check_action(action)
    actor = state.actor_index
    if actor is None:
        raise ValueError("no acting player")
    if action is Action.FOLD:
        return state.fold()
    if action is Action.CHECK_CALL:
        return state.check_or_call()
    if action is Action.ALL_IN:
        return state.complete_bet_or_raise_to(
            state.max_completion_betting_or_raising_to_amount
        )
    fractions = dict(_FRACTIONAL_ACTIONS)
    if action not in fractions:
        raise IllegalActionError(f"unknown action: {action!r}")
    target = street_raise_target(state, fractions[action], actor)
    minimum = state.min_completion_betting_or_raising_to_amount
    maximum = state.max_completion_betting_or_raising_to_amount
    if maximum is None or target < minimum:
        # The target is not a legal raise: fall back to check/call.
        return state.check_or_call()
    if target >= maximum:
        target = maximum
    return state.complete_bet_or_raise_to(target)
