"""Legal-action filtering for trained imitation classifiers."""

from collections.abc import Iterable, Sequence
from pathlib import Path
import pickle
from typing import Any

from copas.imitation.actions import PokerAction
from copas.imitation.features import ACTION_ORDER


def predict_legal_action(
    model: Any,
    features: Sequence[float],
    legal_actions: Iterable[PokerAction | str],
) -> PokerAction:
    """Choose the highest-probability legal class with a check/call fallback."""
    legal = {PokerAction(action) for action in legal_actions}
    if not legal:
        raise ValueError("at least one legal action is required")

    probabilities = model.predict_proba([features])[0]
    choices = [
        (float(probabilities[index]), PokerAction(label))
        for index, label in enumerate(model.classes_)
        if PokerAction(label) in legal
    ]
    if choices:
        return max(choices, key=lambda choice: choice[0])[1]
    if PokerAction.CHECK_CALL in legal:
        return PokerAction.CHECK_CALL
    return next(action for action in ACTION_ORDER if action in legal)


def load_model(path: Path) -> Any:
    """Load a trusted model artifact produced by the local training pipeline."""
    with path.open("rb") as stream:
        return pickle.load(stream)
