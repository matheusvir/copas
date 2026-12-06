import pytest

from copas.imitation.actions import PokerAction
from copas.imitation.policy import predict_legal_action


class StubModel:
    classes_ = ["fold", "check_call", "pot"]

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = probabilities

    def predict_proba(self, features: list[list[float]]) -> list[list[float]]:
        assert len(features) == 1
        return [self.probabilities]


def test_policy_masks_the_most_likely_illegal_action() -> None:
    model = StubModel([0.7, 0.1, 0.2])

    action = predict_legal_action(
        model,
        [0.0],
        [PokerAction.CHECK_CALL, PokerAction.POT],
    )

    assert action is PokerAction.POT


def test_policy_falls_back_to_check_call_if_no_model_class_is_legal() -> None:
    model = StubModel([1.0, 0.0, 0.0])

    action = predict_legal_action(
        model,
        [0.0],
        [PokerAction.CHECK_CALL, PokerAction.POT],
    )

    assert action is PokerAction.CHECK_CALL


def test_policy_requires_a_nonempty_legal_action_set() -> None:
    with pytest.raises(ValueError):
        predict_legal_action(StubModel([1.0, 0.0, 0.0]), [0.0], [])
