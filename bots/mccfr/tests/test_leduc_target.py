import json

import pytest

from bots.mccfr.scripts import leduc_target, small_games
from bots.mccfr.scripts.small_games import Checkpoint


@pytest.mark.parametrize(
    ("value", "expected"),
    [(0.02712, 0.028), (0.027, 0.027), (0.0271, 0.028), (0.0999, 0.1), (1.234, 1.3)],
)
def test_ceil_sig(value, expected):
    assert leduc_target.ceil_sig(value, 2) == expected


def test_target_is_worst_seed_rounded_up():
    assert leduc_target.derive_target({0: 0.0251, 1: 0.0273, 2: 0.0262}) == 0.028


def test_missing_seed_is_rejected():
    with pytest.raises(ValueError, match="seeds"):
        leduc_target.derive_target({0: 0.02, 1: 0.02})


def _write_synthetic(csv_dir, finals, iters=leduc_target.RULE_ITERS):
    for seed, value in finals.items():
        path = csv_dir / small_games.default_out("leduc", "es_mccfr", seed).name
        small_games.write_csv(
            path,
            {"game": "leduc", "solver": "es_mccfr", "seed": seed},
            [Checkpoint(iters // 2, 1.0, value * 2), Checkpoint(iters, 2.0, value)],
        )


def test_rule_is_idempotent_over_same_csvs(tmp_path):
    _write_synthetic(tmp_path, {0: 0.0251, 1: 0.0273, 2: 0.0262})
    out = tmp_path / "target.json"
    args = ["--csv-dir", str(tmp_path), "--out", str(out)]
    leduc_target.main(args)
    first = json.loads(out.read_text())
    leduc_target.main(args)
    assert json.loads(out.read_text()) == first
    assert first["target"] == 0.028


def test_run_with_wrong_iteration_budget_is_rejected(tmp_path):
    _write_synthetic(tmp_path, {0: 0.03, 1: 0.03, 2: 0.03}, iters=500_000)
    with pytest.raises(ValueError, match="iteration"):
        leduc_target.load_finals(tmp_path)
