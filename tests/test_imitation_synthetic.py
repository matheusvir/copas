import json
from io import BytesIO
from pathlib import Path
import random

from pokerkit import HandHistory

from copas.backend.tables import create_game
from copas.imitation.actions import PokerAction, action_from_pot_fraction
from copas.imitation.features import FEATURE_SIZE, PLAYER_COUNT_FEATURE_START
from copas.imitation.policy import RoutedImitationModel
from copas.imitation.synthetic import (
    SOURCE_KIND,
    _dealable_cards,
    _legal_actions_with_targets,
    _play_hand,
    _validate_history_trace,
    _write_mixed_dataset,
)


class UniformPolicy:
    classes_ = [action.value for action in PokerAction]

    def predict_proba(self, features: list[list[float]]) -> list[list[float]]:
        probability = 1 / len(self.classes_)
        return [[probability] * len(self.classes_) for _ in features]


class FixedPolicy:
    classes_ = ["check_call", "fold"]

    def __init__(self, probabilities: list[float]) -> None:
        self.probabilities = probabilities

    def predict_proba(self, features: list[list[float]]) -> list[list[float]]:
        return [self.probabilities[:] for _ in features]

    def predict(self, features: list[list[float]]) -> list[str]:
        return [
            self.classes_[max(range(2), key=self.probabilities.__getitem__)]
            for _ in features
        ]


def test_generated_hand_is_seeded_and_phh_trace_round_trips() -> None:
    policy = UniformPolicy()
    previous_random_state = random.getstate()
    first, first_trace, first_profiles = _play_hand(12, seed=42, model=policy)
    second, second_trace, second_profiles = _play_hand(12, seed=42, model=policy)

    first_bytes = BytesIO()
    second_bytes = BytesIO()
    first.dump(first_bytes)
    second.dump(second_bytes)

    assert first_bytes.getvalue() == second_bytes.getvalue()
    assert first_trace == second_trace
    assert first_profiles == second_profiles
    assert random.getstate() == previous_random_state
    examples = _validate_history_trace(
        HandHistory.loads(first_bytes.getvalue().decode("utf-8")),
        first_trace,
        hand_id="seeded-test",
    )
    assert examples
    assert all(example.player_count == 3 for example in examples)
    assert all(example.source_kind == SOURCE_KIND for example in examples)


def test_routed_model_preserves_observed_policy_and_routes_only_three_players() -> None:
    fallback = FixedPolicy([0.8, 0.2])
    specialist = FixedPolicy([0.1, 0.9])
    model = RoutedImitationModel(fallback, {3: specialist})

    def features_for(player_count: int) -> list[float]:
        features = [0.0] * FEATURE_SIZE
        features[PLAYER_COUNT_FEATURE_START + player_count - 2] = 1.0
        return features

    rows = [features_for(players) for players in (2, 3, 6)]
    probabilities = model.predict_proba(rows)

    assert probabilities == [[0.8, 0.2], [0.1, 0.9], [0.8, 0.2]]
    assert model.predict(rows) == ["check_call", "fold", "check_call"]


def test_generated_bet_targets_are_legal_and_bucket_consistently() -> None:
    state = create_game()((200, 200, 200), 3)
    rng = random.Random(7)
    for _ in range(3):
        state.deal_hole("".join(_dealable_cards(state, rng, 2)))
    actor = state.actor_index
    assert actor is not None

    legal_actions = _legal_actions_with_targets(state, actor)
    assert legal_actions
    for action, target in legal_actions.items():
        if target is None:
            assert action in {PokerAction.FOLD, PokerAction.CHECK_CALL}
            continue
        assert state.can_complete_bet_or_raise_to(target)
        chips = target - state.bets[actor]
        assert action_from_pot_fraction(
            chips / state.total_pot_amount,
            is_all_in=chips >= state.stacks[actor],
        ) is action


def test_mixed_dataset_keeps_observed_and_synthetic_provenance(
    tmp_path: Path,
) -> None:
    observed = tmp_path / "observed.jsonl"
    synthetic = tmp_path / "synthetic.jsonl"
    output = tmp_path / "mixed.jsonl"
    with observed.open("w", encoding="utf-8") as stream:
        for players in (2, 6):
            for street in range(4):
                stream.write(
                    json.dumps(
                        {
                            "features": [0.0],
                            "label": "check_call",
                            "player_count": players,
                            "street": street,
                            "hand_id": f"observed-{players}-{street}",
                        }
                    )
                    + "\n"
                )
    with synthetic.open("w", encoding="utf-8") as stream:
        for street in range(4):
            stream.write(
                json.dumps(
                    {
                        "features": [1.0],
                        "label": "fold",
                        "player_count": 3,
                        "street": street,
                        "hand_id": f"synthetic-{street}",
                        "source_kind": SOURCE_KIND,
                    }
                )
                + "\n"
            )

    counts = _write_mixed_dataset(
        observed,
        synthetic,
        output,
        per_stratum=1,
        seed=5,
    )
    rows = [json.loads(line) for line in output.read_text().splitlines()]

    assert len(rows) == 12
    assert counts["observed_phh", 2, 0] == 1
    assert counts[SOURCE_KIND, 3, 3] == 1
    assert {
        row["source_kind"] for row in rows if row["player_count"] == 3
    } == {SOURCE_KIND}
    assert {
        row["source_kind"] for row in rows if row["player_count"] in (2, 6)
    } == {"observed_phh"}
