"""Legal-action filtering for trained imitation classifiers."""

from collections.abc import Iterable, Sequence
from pathlib import Path
import pickle
from typing import Any

from copas.imitation.actions import PokerAction
from copas.imitation.features import ACTION_ORDER, PLAYER_COUNT_FEATURE_START

ROUTED_MODEL_ARTIFACT_TYPE = "copas-routed-imitation-v1"


class RoutedImitationModel:
    """Route N=3 to a specialist while preserving the observed fallback model."""

    def __init__(
        self,
        fallback_model: Any,
        player_count_models: dict[int, Any],
    ) -> None:
        self.fallback_model = fallback_model
        self.player_count_models = dict(player_count_models)
        self.classes_ = list(fallback_model.classes_)
        expected_classes = set(self.classes_)
        for player_count, model in self.player_count_models.items():
            if set(model.classes_) != expected_classes:
                raise ValueError(
                    f"model for N={player_count} has a different action vocabulary"
                )

    def predict_proba(self, features_batch: list[list[float]]) -> list[list[float]]:
        probabilities: list[list[float]] = []
        for features in features_batch:
            start = PLAYER_COUNT_FEATURE_START
            end = start + 5
            if len(features) < end:
                raise ValueError("features do not contain the player-count encoding")
            player_count_features = [
                float(value) for value in features[start:end]
            ]
            if sum(value > 0.5 for value in player_count_features) != 1:
                raise ValueError("features contain an invalid player-count encoding")
            player_count_index = max(
                range(5),
                key=player_count_features.__getitem__,
            )
            player_count = player_count_index + 2
            model = self.player_count_models.get(player_count, self.fallback_model)
            model_probabilities = model.predict_proba([features])[0]
            class_probabilities = {
                str(label): float(probability)
                for label, probability in zip(
                    model.classes_,
                    model_probabilities,
                )
            }
            probabilities.append(
                [
                    class_probabilities.get(str(label), 0.0)
                    for label in self.classes_
                ]
            )
        return probabilities

    def predict(self, features_batch: list[list[float]]) -> list[str]:
        probabilities = self.predict_proba(features_batch)
        return [
            self.classes_[
                max(range(len(row)), key=row.__getitem__)
            ]
            for row in probabilities
        ]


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
        artifact = pickle.load(stream)
    if (
        isinstance(artifact, dict)
        and artifact.get("artifact_type") == ROUTED_MODEL_ARTIFACT_TYPE
    ):
        return RoutedImitationModel(
            artifact["fallback_model"],
            artifact["player_count_models"],
        )
    return artifact
