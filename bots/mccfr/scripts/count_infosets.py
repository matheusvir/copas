"""Count infosets of the heads-up abstract MCCFR game (design D3).

Only the betting tree is enumerated; cards enter as a per-street bucket multiplier
(imperfect recall: infoset = player, street, current-street bucket, betting history):

    infosets = sum over streets of decision_nodes(street) * buckets(street)

Bet sizes follow OpenSpiel's universal_poker `fchpa` abstraction, so the counted tree is
the same game that time_per_iter.py times. Chips: blinds 1/2, stack 200 (100 bb).

Example:
    python -m bots.mccfr.scripts.count_infosets --buckets 169,100,50,30 --max-raises 2
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from bots.mccfr.runinfo import ARTIFACTS_DIR, run_info

STREETS = ("preflop", "flop", "turn", "river")
INFOSET_CEILING = 10**6

# Players follow OpenSpiel's universal_poker numbering for heads-up: 0 = big blind,
# 1 = small blind. The small blind acts first preflop, the big blind first postflop.
BB, SB = 0, 1

FOLD, CALL, HALF_POT, POT, ALL_IN = "fold", "call", "half_pot", "pot", "all_in"


@dataclass(frozen=True)
class BettingRules:
    stack: int = 200
    small_blind: int = 1
    big_blind: int = 2
    # Aggressive actions (bet, raise or all-in) allowed per street; None means no cap.
    # The posted big blind does not count.
    max_raises: tuple[int | None, ...] = (2, 2, 2, 2)
    # Reproduce OpenSpiel's quirk of hiding half pot whenever a pot raise would exceed
    # the stack. Used only to cross-check the enumerator against universal_poker.
    openspiel_compat: bool = False


def legal_actions(rules: BettingRules, contrib: tuple[int, int], player: int, raises: int,
                  street: int) -> list[str]:
    """Abstract actions available to `player`, given cumulative contributions over the hand."""
    top = max(contrib)
    to_call = top - contrib[player]
    actions = [FOLD] if to_call > 0 else []
    actions.append(CALL)

    cap = rules.max_raises[street]
    can_raise = top < rules.stack and (cap is None or raises < cap)
    if not can_raise:
        return actions

    # In heads-up, after calling, the pot is 2 * top, so fchpa sizes reduce to:
    half_to, pot_to = 2 * top, 3 * top
    if rules.openspiel_compat:
        if pot_to <= rules.stack:
            actions += [HALF_POT, POT]
        if pot_to != rules.stack:
            actions.append(ALL_IN)
    else:
        # A size that reaches or exceeds the stack collapses into the all-in node.
        if half_to < rules.stack:
            actions.append(HALF_POT)
        if pot_to < rules.stack:
            actions.append(POT)
        actions.append(ALL_IN)
    return actions


def _raise_to(action: str, top: int, stack: int) -> int:
    return {HALF_POT: 2 * top, POT: 3 * top, ALL_IN: stack}[action]


def count_decision_nodes(rules: BettingRules) -> tuple[int, ...]:
    """Number of decision nodes (distinct betting histories) per street."""

    @lru_cache(maxsize=None)
    def walk(street: int, player: int, contrib: tuple[int, int], raises: int,
             acted: int) -> tuple[int, ...]:
        counts = [0] * len(STREETS)
        counts[street] = 1
        top = max(contrib)
        for action in legal_actions(rules, contrib, player, raises, street):
            if action == FOLD:
                continue
            nxt = list(contrib)
            nxt_raises = raises
            if action == CALL:
                nxt[player] = top
            else:
                nxt[player] = _raise_to(action, top, rules.stack)
                nxt_raises += 1
            nxt_acted = acted | (1 << player)
            if nxt[0] == nxt[1] and nxt_acted == 0b11:
                # Street closed. A called all-in or the river goes to showdown.
                if street == len(STREETS) - 1 or nxt[0] == rules.stack:
                    continue
                sub = walk(street + 1, BB, tuple(nxt), 0, 0)
            else:
                sub = walk(street, 1 - player, tuple(nxt), nxt_raises, nxt_acted)
            counts = [a + b for a, b in zip(counts, sub)]
        return tuple(counts)

    return walk(0, SB, (rules.big_blind, rules.small_blind), 0, 0)


def count_infosets(buckets: tuple[int, ...], rules: BettingRules) -> dict[str, object]:
    if len(buckets) != len(STREETS) or min(buckets) < 1:
        raise ValueError("buckets needs one positive value per street (preflop, flop, turn, river)")
    nodes = count_decision_nodes(rules)
    per_street = {s: n * b for s, n, b in zip(STREETS, nodes, buckets)}
    total = sum(per_street.values())
    return {
        "buckets": dict(zip(STREETS, buckets)),
        "max_raises": dict(zip(STREETS, rules.max_raises)),
        "stack": rules.stack,
        "blinds": [rules.small_blind, rules.big_blind],
        "openspiel_compat": rules.openspiel_compat,
        "decision_nodes": dict(zip(STREETS, nodes)),
        "decision_nodes_total": sum(nodes),
        "infosets": per_street,
        "infosets_total": total,
        "ceiling": INFOSET_CEILING,
        "within_ceiling": total <= INFOSET_CEILING,
    }


def parse_int_list(text: str, n: int, allow_none: bool = False) -> tuple[int | None, ...]:
    parts = text.split(",")
    if len(parts) == 1:
        parts = parts * n
    if len(parts) != n:
        raise argparse.ArgumentTypeError(f"expected 1 or {n} comma-separated values, got {text!r}")
    values: list[int | None] = []
    for p in parts:
        if allow_none and p.strip().lower() in ("none", "-1"):
            values.append(None)
        else:
            values.append(int(p))
    return tuple(values)


def label(result: dict[str, object]) -> str:
    b = "-".join(str(v) for v in result["buckets"].values())
    r = "-".join("x" if v is None else str(v) for v in result["max_raises"].values())
    return f"{b}_r{r}_s{result['stack']}"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Count infosets of the HU abstract game")
    parser.add_argument("--buckets", default="169,100,50,30",
                        help="buckets per street: preflop,flop,turn,river")
    parser.add_argument("--max-raises", default="2",
                        help="raise cap: one value or one per street; 'none' disables")
    parser.add_argument("--stack", type=int, default=200)
    parser.add_argument("--openspiel-compat", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)

    rules = BettingRules(
        stack=args.stack,
        max_raises=parse_int_list(args.max_raises, len(STREETS), allow_none=True),
        openspiel_compat=args.openspiel_compat,
    )
    result = count_infosets(parse_int_list(args.buckets, len(STREETS)), rules)
    result["env"] = run_info()
    out = args.out or ARTIFACTS_DIR / "sizing" / f"infosets_{label(result)}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: result[k] for k in ("buckets", "max_raises", "decision_nodes",
                                             "infosets", "infosets_total", "within_ceiling")},
                     indent=2))
    print(f"-> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
