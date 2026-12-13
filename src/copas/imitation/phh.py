"""PHH parsing and reproducible conversion to imitation examples."""

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
from decimal import Decimal, DecimalException
import re

from pokerkit import HandHistory

from copas.imitation.actions import PokerAction, action_from_pot_fraction
from copas.imitation.features import encode_state

_PLAYER_ACTION = re.compile(
    r"^p(?P<player>\d+)\s+(?P<action>f|cc|cbr)"
    r"(?:\s+(?P<amount>\d+(?:\.\d+)?))?$"
)


@dataclass(frozen=True)
class TrainingExample:
    """One observed decision and its fixed-width state representation."""

    features: tuple[float, ...]
    label: PokerAction
    player_count: int
    street: int
    hand_id: str = ""
    actor_index: int = -1
    action_text: str = ""
    source_kind: str = "observed_phh"


def _parse_action(
    action_text: str,
    state: object,
) -> tuple[int, PokerAction] | None:
    match = _PLAYER_ACTION.fullmatch(action_text.strip())
    if match is None:
        return None

    player_index = int(match.group("player")) - 1
    if not 0 <= player_index < state.player_count:
        return None
    current_actor = getattr(state, "actor_index", None)
    if current_actor is not None and current_actor != player_index:
        return None

    action_code = match.group("action")
    if action_code == "f":
        return player_index, PokerAction.FOLD
    if action_code == "cc":
        return player_index, PokerAction.CHECK_CALL

    amount_text = match.group("amount")
    if amount_text is None:
        return player_index, PokerAction.CHECK_CALL

    target_bet = Decimal(amount_text)
    chips_to_commit = target_bet - Decimal(str(state.bets[player_index]))
    if chips_to_commit <= 0:
        return player_index, PokerAction.CHECK_CALL

    try:
        pot_before_action = Decimal(str(state.total_pot_amount))
        remaining_stack = Decimal(str(state.stacks[player_index]))
        label = action_from_pot_fraction(
            float(chips_to_commit / pot_before_action),
            is_all_in=chips_to_commit >= remaining_stack,
        )
    except (ValueError, ZeroDivisionError, DecimalException, OverflowError):
        label = PokerAction.CHECK_CALL
    return player_index, label


def examples_from_phh(
    text: str,
    *,
    hand_id: str = "",
    source_kind: str = "observed_phh",
) -> Iterator[TrainingExample]:
    """Yield known-card player decisions from one PHH hand.

    A sizing is the chips added by the action divided by the total pot before
    the action (including outstanding bets). Invalid/unsupported sizings fall
    back to check/call, as specified by the project plan.
    """
    history = HandHistory.loads(text)
    yield from examples_from_history(
        history,
        hand_id=hand_id,
        source_kind=source_kind,
    )


def examples_from_history(
    history: HandHistory,
    *,
    hand_id: str = "",
    source_kind: str = "observed_phh",
) -> Iterator[TrainingExample]:
    """Yield known-card player decisions from an already-parsed hand."""
    state_actions = iter(history.state_actions)
    initial_state, _ = next(state_actions)
    previous_state = deepcopy(initial_state)
    recent_actions: list[tuple[int, PokerAction]] = []

    for current_state, raw_action in state_actions:
        if raw_action is not None:
            parsed = _parse_action(raw_action, previous_state)
            if parsed is not None:
                actor_index, label = parsed
                try:
                    features = encode_state(
                        previous_state,
                        actor_index,
                        recent_actions,
                        history.min_bet
                        or max(history.blinds_or_straddles or [0])
                        or 1,
                    )
                except ValueError:
                    # Hand histories may censor the actor's private cards.
                    pass
                else:
                    yield TrainingExample(
                        features=features,
                        label=label,
                        player_count=previous_state.player_count,
                        street=previous_state.street_index,
                        hand_id=hand_id,
                        actor_index=actor_index,
                        action_text=raw_action,
                        source_kind=source_kind,
                    )
                recent_actions.append(parsed)
                del recent_actions[:-8]

        # PokerKit advances the same mutable State object for each transition.
        previous_state = deepcopy(current_state)
