from pathlib import Path

import pytest

from copas.imitation.smoke import run_smoke_hand


class CallingModel:
    classes_ = ["fold", "check_call"]

    def predict_proba(self, features: list[list[float]]) -> list[list[float]]:
        return [[0.05, 0.95]]


@pytest.mark.parametrize("player_count", [2, 3, 6])
def test_seeded_smoke_plays_and_writes_reproducible_phh(
    tmp_path: Path,
    player_count: int,
) -> None:
    first_path = tmp_path / f"first-{player_count}.phh"
    second_path = tmp_path / f"second-{player_count}.phh"

    first = run_smoke_hand(
        CallingModel(),
        player_count=player_count,
        seed=42,
        output=first_path,
    )
    second = run_smoke_hand(
        CallingModel(),
        player_count=player_count,
        seed=42,
        output=second_path,
    )

    assert first["decisions"] > 0
    assert first["imitation_decisions"] > 0
    assert first["final_stacks"] == second["final_stacks"]
    assert first_path.read_bytes() == second_path.read_bytes()
    assert "actions = [" in first_path.read_text()
