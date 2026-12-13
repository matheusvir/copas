"""Heuristic bot: Chen pre-flop now, Monte Carlo equity post-flop in step 5."""
from __future__ import annotations

from bots.common.api import Decision, Observation
from bots.heuristic.config import Config
from bots.heuristic.policy import (
    default_config,
    postflop_decision,
    preflop_decision,
)


class HeuristicBot:
    """Chen on the pre-flop and Monte Carlo equity plus pot odds after it."""

    name = "heuristic"

    def __init__(self, config: Config | None = None) -> None:
        self.config = config or default_config()

    def decide(self, observation: Observation) -> Decision:
        if observation.street == "preflop":
            return preflop_decision(observation, self.config)
        return postflop_decision(observation, self.config)
