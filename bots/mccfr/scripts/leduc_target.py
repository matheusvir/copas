"""Derive the Leduc exploitability target from the measured ES-MCCFR curves.

Rule (design D2): pyspiel ES-MCCFR, 10^6 iterations, seeds {0, 1, 2}; the target is the
worst (largest) final NashConv across the seeds, rounded up to 2 significant digits.

Example:
    python -m bots.mccfr.scripts.leduc_target
"""

from __future__ import annotations

import argparse
import json
import sys
from decimal import ROUND_CEILING, Decimal
from pathlib import Path

from bots.mccfr.runinfo import ARTIFACTS_DIR
from bots.mccfr.scripts.small_games import default_out, read_csv

RULE_SOLVER = "es_mccfr"
RULE_ITERS = 1_000_000
RULE_SEEDS = (0, 1, 2)
RULE_SIG_DIGITS = 2
RULE_TEXT = (
    f"max final NashConv of pyspiel {RULE_SOLVER} on Leduc HU, {RULE_ITERS} iterations, "
    f"seeds {list(RULE_SEEDS)}, rounded up to {RULE_SIG_DIGITS} significant digits"
)


def ceil_sig(value: float, digits: int) -> float:
    """Round a positive value up to `digits` significant digits (0.02712 -> 0.028)."""
    if value <= 0:
        raise ValueError("exploitability must be positive")
    d = Decimal(repr(value))
    quantum = Decimal(1).scaleb(d.adjusted() - digits + 1)
    return float(d.quantize(quantum, rounding=ROUND_CEILING))


def derive_target(finals: dict[int, float]) -> float:
    missing = [s for s in RULE_SEEDS if s not in finals]
    if missing:
        raise ValueError(f"missing runs for seeds {missing}")
    return ceil_sig(max(finals[s] for s in RULE_SEEDS), RULE_SIG_DIGITS)


def load_finals(csv_dir: Path | None = None) -> dict[int, float]:
    """Final NashConv per seed, checking each run used the rule's solver and iterations."""
    finals: dict[int, float] = {}
    for seed in RULE_SEEDS:
        path = default_out("leduc", RULE_SOLVER, seed)
        if csv_dir is not None:
            path = csv_dir / path.name
        if not path.exists():
            raise FileNotFoundError(f"{path} not found; run small_games for leduc/{RULE_SOLVER}/seed {seed}")
        _, checkpoints = read_csv(path)
        last = checkpoints[-1]
        if last.iteration != RULE_ITERS:
            raise ValueError(f"{path.name} ends at iteration {last.iteration}, rule needs {RULE_ITERS}")
        finals[seed] = last.nash_conv
    return finals


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Derive the Leduc exploitability target")
    parser.add_argument("--csv-dir", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "sizing" / "leduc_target.json")
    args = parser.parse_args(argv)

    finals = load_finals(args.csv_dir)
    result = {"rule": RULE_TEXT, "finals": finals, "target": derive_target(finals)}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
