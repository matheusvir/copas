"""PHH parsing and reproducible conversion to imitation examples."""

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import dataclass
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

    target_bet = float(amount_text)
    chips_to_commit = target_bet - state.bets[player_index]
    if chips_to_commit <= 0:
        return player_index, PokerAction.CHECK_CALL

    pot_before_action = state.total_pot_amount
    try:
        label = action_from_pot_fraction(
            chips_to_commit / pot_before_action,
            is_all_in=chips_to_commit >= state.stacks[player_index],
        )
    except (ValueError, ZeroDivisionError):
        label = PokerAction.CHECK_CALL
    return player_index, label


def examples_from_phh(
    text: str,
    *,
    hand_id: str = "",
) -> Iterator[TrainingExample]:
    """Yield known-card player decisions from one PHH hand.

    A sizing is the chips added by the action divided by the total pot before
    the action (including outstanding bets). Invalid/unsupported sizings fall
    back to check/call, as specified by the project plan.
    """
    history = HandHistory.loads(text)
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
                    )
                recent_actions.append(parsed)
                del recent_actions[:-8]

        # PokerKit advances the same mutable State object for each transition.
        previous_state = deepcopy(current_state)
