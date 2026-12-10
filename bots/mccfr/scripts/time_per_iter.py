"""Time one ES-MCCFR iteration of OpenSpiel's C++ solver on HUNL fchpa (design D4, part 1).

universal_poker has no raise cap and keys infostates by exact cards, so the raw number is an
upper bound for the abstract game; sizing_report.py also scales it by the decision-node ratio.

Example:
    python -m bots.mccfr.scripts.time_per_iter --iters 10000 --warmup 1000 --seed 0
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

import pyspiel

from bots.mccfr.hunl import load_hunl
from bots.mccfr.runinfo import ARTIFACTS_DIR, run_info


def percentile(sorted_values: list[float], q: float) -> float:
    idx = min(len(sorted_values) - 1, max(0, round(q * (len(sorted_values) - 1))))
    return sorted_values[idx]


def time_iterations(iters: int, warmup: int, seed: int, stack: int) -> dict[str, float]:
    solver = pyspiel.ExternalSamplingMCCFRSolver(load_hunl(stack), seed=seed)
    for _ in range(warmup):
        solver.run_iteration()
    samples = []
    for _ in range(iters):
        start = time.perf_counter()
        solver.run_iteration()
        samples.append(time.perf_counter() - start)
    samples.sort()
    return {
        "mean_ms": statistics.fmean(samples) * 1e3,
        "p50_ms": percentile(samples, 0.50) * 1e3,
        "p95_ms": percentile(samples, 0.95) * 1e3,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Time ES-MCCFR iterations on OpenSpiel HUNL fchpa")
    parser.add_argument("--iters", type=int, default=10_000)
    parser.add_argument("--warmup", type=int, default=1_000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stack", type=int, default=200)
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "sizing" / "time_per_iter.json")
    args = parser.parse_args(argv)

    result = {
        "game": "universal_poker HUNL fchpa (no raise cap, exact cards)",
        "solver": "pyspiel.ExternalSamplingMCCFRSolver",
        "iters": args.iters,
        "warmup": args.warmup,
        "seed": args.seed,
        "stack": args.stack,
        **time_iterations(args.iters, args.warmup, args.seed, args.stack),
        "env": run_info(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
