"""Reproducible heads-up match: heuristic bot versus the seeded random bot.

Writes ``match.log`` plus one PHH file per hand and prints a deterministic
summary. The same seed and hand count must produce byte-identical output.
"""
from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

from bots.common.phh import final_payoffs, load_phh
from bots.common.random_bot import RandomBot
from bots.common.runner import log_header, play_match, write_match
from bots.heuristic.bot import HeuristicBot

HEURISTIC_NAME = "heuristic"
RANDOM_NAME = "random"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Play the heuristic bot against the random bot with a fixed seed.",
    )
    parser.add_argument("--seed", default="42", help="text seed for deck and bots")
    parser.add_argument(
        "--hands",
        type=int,
        default=100,
        help="number of heads-up hands to play",
    )
    parser.add_argument(
        "--out",
        default=None,
        help="output directory (default: artifacts/heuristic/seed<seed>)",
    )
    args = parser.parse_args(argv)
    if not args.seed:
        parser.error("--seed must not be empty")
    if args.hands < 1:
        parser.error("--hands must be at least 1")
    return args


def build_bots(seed: str):
    return [HeuristicBot(), RandomBot(seed, 1)]


def tally(match) -> dict[str, dict[str, int]]:
    """Net chips and hand results per player name across rotated seats."""
    stats = {
        name: {"net": 0, "wins": 0, "ties": 0, "losses": 0}
        for name in (HEURISTIC_NAME, RANDOM_NAME)
    }
    for record in match.records:
        for seat, name in enumerate(record.players):
            payoff = record.payoffs[seat]
            stats[name]["net"] += payoff
            if payoff > 0:
                stats[name]["wins"] += 1
            elif payoff == 0:
                stats[name]["ties"] += 1
            else:
                stats[name]["losses"] += 1
    return stats


def summary(match) -> str:
    stats = tally(match)
    lines = [f"summary: seed={match.seed} hands={match.hands}"]
    for name in (HEURISTIC_NAME, RANDOM_NAME):
        row = stats[name]
        lines.append(
            f"{name}: net={row['net']:+d} chips "
            f"wins={row['wins']} ties={row['ties']} losses={row['losses']}"
        )
    return "\n".join(lines)


def verify_roundtrip(match, directory: str | Path) -> None:
    """Replay every written hand and require the payoffs to agree."""
    directory = Path(directory)
    for record in match.records:
        path = directory / f"hand-{record.hand_no + 1:04d}.phh"
        history = load_phh(path)
        if final_payoffs(history) != list(record.payoffs):
            raise RuntimeError(
                f"PHH round-trip mismatch for {path.name}: "
                f"{final_payoffs(history)} != {list(record.payoffs)}"
            )


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    out_dir = Path(args.out or Path("artifacts") / "heuristic" / f"seed{args.seed}")

    match = play_match(
        args.seed,
        args.hands,
        build_bots(args.seed),
        [HEURISTIC_NAME, RANDOM_NAME],
    )
    written = write_match(match, out_dir)
    verify_roundtrip(match, written)

    print(log_header(match.seed, match.hands))
    print(summary(match))
    print(f"wrote {args.hands} hands and match.log to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
