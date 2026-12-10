"""Run OpenSpiel CFR-family solvers on Kuhn or Leduc (heads-up) and record exploitability.

Example:
    python -m bots.mccfr.scripts.small_games --game kuhn --solver es_mccfr \
        --iters 20000 --seed 0 --eval-every 1000
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import pyspiel
from open_spiel.python.algorithms import discounted_cfr, exploitability

from bots.mccfr.runinfo import ARTIFACTS_DIR, run_info

GAMES = {"kuhn": "kuhn_poker", "leduc": "leduc_poker"}
SOLVERS = ("cfr", "es_mccfr", "dcfr")
CSV_FIELDS = ("iteration", "elapsed_s", "nash_conv")


@dataclass(frozen=True)
class Checkpoint:
    iteration: int
    elapsed_s: float
    nash_conv: float


def validate(game: str, solver: str) -> None:
    if game not in GAMES:
        raise ValueError(f"unknown game {game!r}; valid options: {', '.join(GAMES)}")
    if solver not in SOLVERS:
        raise ValueError(f"unknown solver {solver!r}; valid options: {', '.join(SOLVERS)}")


class _Runner:
    """Uniform step/evaluate interface over the C++ and Python solvers."""

    def __init__(self, game: pyspiel.Game, solver: str, seed: int):
        self._game = game
        self._solver_name = solver
        if solver == "cfr":
            self._solver = pyspiel.CFRSolver(game)
        elif solver == "es_mccfr":
            self._solver = pyspiel.ExternalSamplingMCCFRSolver(game, seed=seed)
        else:  # dcfr: Python only in OpenSpiel; deterministic, so the seed does not apply
            self._solver = discounted_cfr.DCFRSolver(game)

    def step(self) -> None:
        if self._solver_name == "es_mccfr":
            self._solver.run_iteration()
        else:
            self._solver.evaluate_and_update_policy()

    def nash_conv(self) -> float:
        policy = self._solver.average_policy()
        if self._solver_name == "dcfr":
            return float(exploitability.nash_conv(self._game, policy))
        return float(pyspiel.nash_conv(self._game, policy))


def run(game: str, solver: str, iters: int, seed: int, eval_every: int) -> list[Checkpoint]:
    """Run `iters` iterations, evaluating NashConv every `eval_every` and at the end.

    Elapsed time counts solver iterations only, not the evaluations.
    """
    validate(game, solver)
    if iters < 1 or eval_every < 1:
        raise ValueError("iters and eval_every must be positive")
    runner = _Runner(pyspiel.load_game(GAMES[game]), solver, seed)
    checkpoints: list[Checkpoint] = []
    elapsed = 0.0
    for it in range(1, iters + 1):
        start = time.perf_counter()
        runner.step()
        elapsed += time.perf_counter() - start
        if it % eval_every == 0 or it == iters:
            checkpoints.append(Checkpoint(it, elapsed, runner.nash_conv()))
    return checkpoints


def default_out(game: str, solver: str, seed: int) -> Path:
    return ARTIFACTS_DIR / "small_games" / f"{game}_{solver}_s{seed}.csv"


def write_csv(path: Path, meta: dict[str, object], checkpoints: list[Checkpoint]) -> None:
    """CSV with `# key: value` header lines describing the run, then the curve."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        for key, value in meta.items():
            fh.write(f"# {key}: {value}\n")
        writer = csv.writer(fh)
        writer.writerow(CSV_FIELDS)
        for cp in checkpoints:
            writer.writerow((cp.iteration, f"{cp.elapsed_s:.6f}", repr(cp.nash_conv)))


def read_csv(path: Path) -> tuple[dict[str, str], list[Checkpoint]]:
    meta: dict[str, str] = {}
    rows: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith("# "):
            key, _, value = line[2:].partition(": ")
            meta[key] = value
        elif line:
            rows.append(line)
    reader = csv.DictReader(rows)
    checkpoints = [
        Checkpoint(int(r["iteration"]), float(r["elapsed_s"]), float(r["nash_conv"])) for r in reader
    ]
    return meta, checkpoints


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--game", required=True, choices=GAMES)
    parser.add_argument("--solver", required=True, choices=SOLVERS)
    parser.add_argument("--iters", type=int, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--eval-every", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    checkpoints = run(args.game, args.solver, args.iters, args.seed, args.eval_every)
    out = args.out or default_out(args.game, args.solver, args.seed)
    meta = {
        "game": args.game,
        "solver": args.solver,
        "seed": args.seed if args.solver != "dcfr" else f"{args.seed} (not used: deterministic)",
        "iters": args.iters,
        **run_info(),
    }
    write_csv(out, meta, checkpoints)
    final = checkpoints[-1]
    print(f"{args.game} {args.solver} seed={args.seed} iters={final.iteration} "
          f"nash_conv={final.nash_conv:.6g} elapsed={final.elapsed_s:.2f}s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
