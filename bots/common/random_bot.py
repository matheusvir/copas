"""Seeded uniform-random opponent.

The generator is keyed by the bot's index in the match list, never by seat, so
rotating seats does not reset or change a bot's stream.
"""
from __future__ import annotations

import random

from bots.common.api import Action, Decision, Observation
from bots.common.seeding import bot_seed_text, derive_seed


class RandomBot:
    """Uniform choice over the legal action mask."""

    def __init__(self, seed: str, bot_index: int) -> None:
        if not isinstance(bot_index, int) or bot_index < 0:
            raise ValueError(f"bot_index must be a non-negative int: {bot_index!r}")
        self.seed = seed
        self.bot_index = bot_index
        self.seed_text = bot_seed_text(seed, bot_index)
        self._rng = random.Random(derive_seed(self.seed_text))

    def decide(self, observation: Observation) -> Decision:
        # Sorting by value keeps the mapping from mask to draw deterministic.
        actions = sorted(observation.legal_actions, key=lambda action: action.value)
        action = self._rng.choice(actions)
        return Decision(action, "uniform random")
