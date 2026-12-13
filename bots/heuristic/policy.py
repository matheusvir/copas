"""Pre-flop policy driven by the Chen formula.

Heads-up premise: ``to_call >= 2`` means there was a raise in front. In
heads-up the small blind owes exactly 1 when nobody raised; any raise pushes
the amount to call to 2 or more. This rule is false for N>2 and is documented
as a v0 limitation.
"""
from __future__ import annotations

from functools import lru_cache

from bots.common.adapter import pot_odds
from bots.common.api import Action, Decision, IllegalActionError, Observation
from bots.heuristic.chen import chen_score
from bots.heuristic.config import Config, load_config
from bots.heuristic.equity import DEFAULT_SIMULATIONS, estimate_equity


@lru_cache(maxsize=1)
def default_config() -> Config:
    return load_config()


def has_raise(observation: Observation) -> bool:
    """Heads-up raise detection: a raise is present iff ``to_call >= 2``."""
    return observation.to_call >= 2


def preflop_range(
    score: int,
    observation: Observation,
    config: Config,
) -> Action:
    """Map a Chen score to the wanted action for the current situation."""
    if has_raise(observation):
        if score < config.call_raise_at:
            return Action.FOLD
        if score < config.reraise_at:
            return Action.CHECK_CALL
        if score < config.premium_at:
            return Action.HALF_POT
        return Action.POT

    if observation.position == 0:  # button
        if score < config.open_raise_at:
            return Action.FOLD
        if score < config.premium_at:
            return Action.HALF_POT
        return Action.POT

    if observation.position == 1:  # big blind in heads-up
        if score < config.bb_raise_at:
            return Action.CHECK_CALL
        if score < config.premium_at:
            return Action.HALF_POT
        return Action.POT

    raise ValueError(
        f"unsupported position for the heads-up pre-flop policy: {observation.position!r}"
    )


def legalize(action: Action, mask: frozenset[Action]) -> Action:
    """Return the wanted action if legal, else the safest legal fallback."""
    if action in mask:
        return action
    if Action.CHECK_CALL in mask:
        return Action.CHECK_CALL
    if Action.ALL_IN in mask:
        return Action.ALL_IN
    if Action.FOLD in mask:
        return Action.FOLD
    raise IllegalActionError("no legal fallback action")


def preflop_decision(
    observation: Observation,
    config: Config | None = None,
) -> Decision:
    """Decide the pre-flop action from Chen, with no equity or pot odds."""
    if observation.street != "preflop":
        raise ValueError("preflop_decision requires a pre-flop observation")
    if observation.n_players != 2:
        raise ValueError("the v0 pre-flop policy is heads-up only")
    config = config or default_config()
    score = chen_score(*observation.own_cards)
    wanted = preflop_range(score, observation, config)
    action = legalize(wanted, observation.legal_actions)
    reason = f"chen={score} {wanted.value}"
    if action is not wanted:
        reason += f"->{action.value}"
    return Decision(action, reason, equity=None, pot_odds=None)


def postflop_range(
    equity: float,
    odds: float,
    config: Config,
) -> Action:
    """Map equity and pot odds to the wanted post-flop action.

    Comparisons use ``>=`` for the raise boundaries, so exactly hitting a
    threshold upgrades the action.
    """
    if equity < odds:
        return Action.FOLD
    if equity < odds + config.raise_margin:
        return Action.CHECK_CALL
    if equity < odds + config.strong_margin:
        return Action.HALF_POT
    return Action.POT


def legalize_postflop(action: Action, mask: frozenset[Action]) -> Action:
    """Return a legal post-flop action, collapsing oversized raises to all-in."""
    if action in mask:
        return action
    if action in (Action.HALF_POT, Action.POT) and Action.ALL_IN in mask:
        return Action.ALL_IN
    if Action.CHECK_CALL in mask:
        return Action.CHECK_CALL
    if Action.ALL_IN in mask:
        return Action.ALL_IN
    if Action.FOLD in mask:
        return Action.FOLD
    raise IllegalActionError("no legal fallback action")


def postflop_decision(
    observation: Observation,
    config: Config | None = None,
    simulations: int = DEFAULT_SIMULATIONS,
) -> Decision:
    """Decide the post-flop action from Monte Carlo equity and pot odds."""
    if observation.street == "preflop":
        raise ValueError("postflop_decision requires a post-flop observation")
    config = config or default_config()
    equity = estimate_equity(observation, simulations)
    odds = pot_odds(observation.to_call, observation.pot)
    wanted = postflop_range(equity, odds, config)
    action = legalize_postflop(wanted, observation.legal_actions)
    reason = f"equity={equity:.3f} pot_odds={odds:.3f} {wanted.value}"
    if action is not wanted:
        reason += f"->{action.value}"
    return Decision(action, reason, equity=equity, pot_odds=odds)
