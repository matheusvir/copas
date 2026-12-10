"""Cost of computing hand strength for bucketing, per street, with eval7 (design D4, part 2).

Hand strength is E[HS] against a uniformly random opponent hand: Monte Carlo with a fixed
sample budget on flop and turn, exact enumeration on the river. One ES-MCCFR iteration deals
one hand and needs 2 players x 3 postflop streets = 6 evaluations; preflop is an O(1) lookup.
This measures on-the-fly cost only; precomputed tables are #11's decision.

Example:
    python -m bots.mccfr.scripts.bucket_cost --deals 300 --mc-samples 1000 --seed 0
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

import eval7

from bots.mccfr.runinfo import ARTIFACTS_DIR, run_info

DECK = [r + s for r in "23456789TJQKA" for s in "cdhs"]
BOARD_SIZE = {"flop": 3, "turn": 4, "river": 5}
EVALS_PER_ITERATION = 2  # players; multiplied by the 3 postflop streets


def random_opponent_range() -> eval7.HandRange:
    combos = (DECK[i] + DECK[j] for i in range(52) for j in range(i + 1, 52))
    return eval7.HandRange(",".join(combos))


def hand_strength(hole, board, villain: eval7.HandRange, mc_samples: int) -> float:
    if len(board) == 5:
        return eval7.py_hand_vs_range_exact(hole, villain, board)
    return eval7.py_hand_vs_range_monte_carlo(hole, villain, board, mc_samples)


def measure(deals: int, mc_samples: int, seed: int) -> dict[str, dict[str, float]]:
    rng = random.Random(seed)
    villain = random_opponent_range()
    timings: dict[str, list[float]] = {street: [] for street in BOARD_SIZE}
    for _ in range(deals):
        cards = [eval7.Card(c) for c in rng.sample(DECK, 7)]
        hole, board = cards[:2], cards[2:]
        for street, n in BOARD_SIZE.items():
            start = time.perf_counter()
            hand_strength(hole, board[:n], villain, mc_samples)
            timings[street].append(time.perf_counter() - start)
    return {
        street: {"mean_ms": statistics.fmean(ts) * 1e3, "max_ms": max(ts) * 1e3}
        for street, ts in timings.items()
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Measure eval7 hand-strength cost per street")
    parser.add_argument("--deals", type=int, default=300)
    parser.add_argument("--mc-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "sizing" / "bucket_cost.json")
    args = parser.parse_args(argv)

    per_street = measure(args.deals, args.mc_samples, args.seed)
    per_iteration_ms = EVALS_PER_ITERATION * sum(v["mean_ms"] for v in per_street.values())
    result = {
        "method": {
            "flop": f"Monte Carlo, {args.mc_samples} samples",
            "turn": f"Monte Carlo, {args.mc_samples} samples",
            "river": "exact vs all opponent hands",
        },
        "deals": args.deals,
        "seed": args.seed,
        "per_street": per_street,
        "evals_per_iteration": EVALS_PER_ITERATION * len(BOARD_SIZE),
        "per_iteration_ms": per_iteration_ms,
        "env": run_info(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
