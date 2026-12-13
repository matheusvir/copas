"""Monte Carlo equity with eval7.

Each decision gets a fresh generator seeded from the observation state (not
from a hand/street/decision index), so equity is deterministic and does not
depend on how many decisions came before. Opponents are treated as uniform
random hands in v0.
"""
from __future__ import annotations

import random

import eval7

from bots.common.api import Observation
from bots.common.cards import STANDARD_DECK
from bots.common.seeding import derive_seed

DEFAULT_SIMULATIONS = 200
_CARDS = {card: eval7.Card(card) for card in STANDARD_DECK}


def equity_seed_text(observation: Observation) -> str:
    """Stable state serialisation used to seed one decision's generator."""
    actions = ",".join(sorted(action.value for action in observation.legal_actions))
    parts = [
        f"seat={observation.seat}",
        f"n_players={observation.n_players}",
        f"n_opponents={observation.n_opponents}",
        f"own={','.join(observation.own_cards)}",
        f"board={','.join(observation.board)}",
        f"pot={observation.pot}",
        f"to_call={observation.to_call}",
        f"stacks={','.join(map(str, observation.stacks))}",
        f"button={observation.button_seat}",
        f"position={observation.position}",
        f"actions={actions}",
    ]
    return "mc:" + "|".join(parts)


def sample_showdown(
    observation: Observation,
    rng: random.Random,
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    """Draw a full board and one random hand per opponent without repeats."""
    known = set(observation.own_cards) | set(observation.board)
    remaining = [card for card in STANDARD_DECK if card not in known]
    missing_board = 5 - len(observation.board)
    needed = 2 * observation.n_opponents + missing_board
    if needed > len(remaining):
        raise ValueError("not enough cards left to complete the showdown")
    draw = rng.sample(remaining, needed)
    board = tuple(observation.board) + tuple(draw[:missing_board])
    cursor = missing_board
    opponents = []
    for _ in range(observation.n_opponents):
        opponents.append(tuple(draw[cursor : cursor + 2]))
        cursor += 2
    return board, tuple(opponents)


def estimate_equity(
    observation: Observation,
    simulations: int = DEFAULT_SIMULATIONS,
) -> float:
    """Estimate showdown equity in ``[0, 1]`` by Monte Carlo."""
    if len(observation.board) not in (3, 4, 5):
        raise ValueError("equity requires a flop, turn or river board")
    if simulations < 1:
        raise ValueError("simulations must be positive")

    rng = random.Random(derive_seed(equity_seed_text(observation)))
    hero_cards = [_CARDS[card] for card in observation.own_cards]
    total = 0.0
    for _ in range(simulations):
        board, opponents = sample_showdown(observation, rng)
        board_cards = [_CARDS[card] for card in board]
        hero_score = eval7.evaluate(hero_cards + board_cards)
        best = None
        tied = 0
        for opponent in opponents:
            score = eval7.evaluate([_CARDS[card] for card in opponent] + board_cards)
            if best is None or score > best:
                best = score
                tied = 1
            elif score == best:
                tied += 1
        if hero_score > best:
            total += 1.0
        elif hero_score == best:
            total += 1.0 / (tied + 1)
    return max(0.0, min(1.0, total / simulations))
