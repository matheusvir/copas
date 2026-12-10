"""OpenSpiel heads-up no-limit Hold'em with the contract's 5-action grid (fchpa)."""

from __future__ import annotations

import pyspiel


def load_hunl(stack: int = 200) -> pyspiel.Game:
    """HUNL with blinds 1/2 and `stack` chips each (200 = 100 bb).

    universal_poker numbering: player 0 posts the big blind, player 1 the small blind;
    the small blind acts first preflop and the big blind first on later streets.
    """
    return pyspiel.load_game("universal_poker", {
        "betting": "nolimit",
        "numPlayers": 2,
        "numRounds": 4,
        "blind": "2 1",
        "firstPlayer": "2 1 1 1",
        "numSuits": 4,
        "numRanks": 13,
        "numHoleCards": 2,
        "numBoardCards": "0 3 1 1",
        "stack": f"{stack} {stack}",
        "bettingAbstraction": "fchpa",
    })
