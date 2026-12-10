"""Training and blueprint memory for the abstract HU game (design D5).

- Blueprint: average strategy as float32 per action plus an int64 key per infoset.
- Training: bytes per infostate of OpenSpiel's C++ ES-MCCFR solver, measured as resident-memory
  growth divided by the infostates it stored (counted from its serialization) after a HUNL run.
  If the growth is too small to trust, an analytic upper bound of OpenSpiel's
  CFRInfoStateValues is used instead and the method is recorded.

Example:
    python -m bots.mccfr.scripts.memory --iters 3000 --seed 0 \
        --infosets-json artifacts/sizing/infosets_169-100-50-30_r2-2-2-2_s200.json
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import pickle
import sys
from pathlib import Path

import pyspiel

from bots.mccfr.hunl import load_hunl
from bots.mccfr.runinfo import ARTIFACTS_DIR, run_info

NUM_ACTIONS = 5
BLUEPRINT_PROB_BYTES = 4  # float32
BLUEPRINT_KEY_BYTES = 8  # int64
MIN_TRUSTED_GROWTH_BYTES = 32 * 2**20
VALUES_TABLE_SEPARATOR = "<~>"


def blueprint_bytes(infosets: int, num_actions: int = NUM_ACTIONS) -> int:
    return infosets * (num_actions * BLUEPRINT_PROB_BYTES + BLUEPRINT_KEY_BYTES)


def training_bytes(infosets: int, bytes_per_infoset: float) -> int:
    return round(infosets * bytes_per_infoset)


def openspiel_upper_bound(num_actions: int, key_bytes: float) -> float:
    """CFRInfoStateValues: 4 std::vectors (legal actions as int64, cumulative regrets,
    cumulative policy, current policy as double) plus the key string and a hash-map node."""
    vectors = 4 * (24 + 8 * num_actions)
    hash_node = 64
    return vectors + key_bytes + 32 + hash_node


def resident_bytes() -> int:
    with open("/proc/self/statm") as fh:
        return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def count_serialized_infostates(solver) -> tuple[int, float]:
    """(number of infostates, mean key length) from the solver's serialized values table."""
    text = pickle.dumps(solver).decode("latin1")
    table = text[text.index("[SolverValuesTable]"):].splitlines()[1]
    parts = table.split(VALUES_TABLE_SEPARATOR)
    keys = parts[0::2]
    return len(keys), sum(len(k) for k in keys) / len(keys)


def measure_bytes_per_infostate(iters: int, seed: int, stack: int) -> dict[str, object]:
    game = load_hunl(stack)
    gc.collect()
    before = resident_bytes()
    solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed=seed)
    for _ in range(iters):
        solver.run_iteration()
    growth = resident_bytes() - before
    infostates, key_len = count_serialized_infostates(solver)
    bound = openspiel_upper_bound(NUM_ACTIONS, key_len)
    trusted = growth >= MIN_TRUSTED_GROWTH_BYTES
    return {
        "iters": iters,
        "seed": seed,
        "infostates_stored": infostates,
        "mean_key_bytes": key_len,
        "rss_growth_bytes": growth,
        "rss_bytes_per_infostate": growth / infostates,
        "upper_bound_bytes_per_infostate": bound,
        "method": "rss_growth" if trusted else "analytic_upper_bound",
        "bytes_per_infostate": growth / infostates if trusted else bound,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Training and blueprint memory projection")
    parser.add_argument("--iters", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--stack", type=int, default=200)
    parser.add_argument("--infosets-json", type=Path, required=True,
                        help="output of count_infosets.py for the abstraction being sized")
    parser.add_argument("--out", type=Path, default=ARTIFACTS_DIR / "sizing" / "memory.json")
    args = parser.parse_args(argv)

    infosets = json.loads(args.infosets_json.read_text())["infosets_total"]
    measured = measure_bytes_per_infostate(args.iters, args.seed, args.stack)
    mb = 2**20
    result = {
        "infosets": infosets,
        "infosets_source": str(args.infosets_json),
        "openspiel_measurement": measured,
        "blueprint_formula": f"infosets * ({NUM_ACTIONS} * {BLUEPRINT_PROB_BYTES} B + {BLUEPRINT_KEY_BYTES} B)",
        "blueprint_mb": blueprint_bytes(infosets) / mb,
        "training_formula": "infosets * bytes_per_infostate (OpenSpiel C++ ES-MCCFR)",
        "training_mb": training_bytes(infosets, measured["bytes_per_infostate"]) / mb,
        "env": run_info(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "env"}, indent=2))
    print(f"-> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
