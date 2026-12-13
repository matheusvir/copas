"""Heads-up hand runner over PokerKit.

The runner owns the card deck, drives the bots through the BotAPI, burns and
deals from its own deck and asks the PHH helper for a round-trippable history.
Bots never import PokerKit.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from pokerkit import Automation, HandHistory, NoLimitTexasHoldem

from bots.common.adapter import apply_action, to_observation
from bots.common.api import Bot, Decision
from bots.common.cards import Deck
from bots.common.phh import final_payoffs
from bots.common.seeding import deck_seed_text

AUTOMATIONS = (
    Automation.ANTE_POSTING,
    Automation.BET_COLLECTION,
    Automation.BLIND_OR_STRADDLE_POSTING,
    Automation.HOLE_CARDS_SHOWING_OR_MUCKING,
    Automation.HAND_KILLING,
    Automation.CHIPS_PUSHING,
    Automation.CHIPS_PULLING,
)

STACK = 200
BLINDS = (1, 2)
MAX_OPERATIONS = 200


@dataclass(frozen=True)
class DecisionRecord:
    hand_no: int
    seat: int
    street: str
    action: str
    reason: str
    pot: int
    to_call: int
    equity: float | None
    pot_odds: float | None


@dataclass(frozen=True)
class HandRecord:
    hand_no: int
    button_seat: int
    players: tuple[str, ...]
    payoffs: tuple[int, ...]
    decisions: tuple[DecisionRecord, ...]
    phh_text: str


def button_seat_for_hand(hand_no: int, n_players: int = 2) -> int:
    """Rotate the button one seat per hand (heads-up v0)."""
    if n_players < 2:
        raise ValueError("n_players must be at least 2")
    return hand_no % n_players


def _new_game() -> NoLimitTexasHoldem:
    return NoLimitTexasHoldem(AUTOMATIONS, True, (0, 0), BLINDS, 2)


def play_hand(
    seed: str,
    hand_no: int,
    bots: Sequence[Bot],
    names: Sequence[str],
    button_seat: int | None = None,
) -> HandRecord:
    """Play one heads-up hand and return its record plus PHH text."""
    if len(bots) != 2 or len(names) != 2:
        raise ValueError("the v0 runner is heads-up only")
    if button_seat is None:
        button_seat = button_seat_for_hand(hand_no, 2)

    deck = Deck(deck_seed_text(seed, hand_no))
    game = _new_game()
    state = game(STACK, 2)

    while state.can_deal_hole():
        state.deal_hole("".join(deck.draw(2)))

    decisions: list[DecisionRecord] = []
    operations = 0
    while state.status:
        operations += 1
        if operations > MAX_OPERATIONS:
            raise RuntimeError("hand did not terminate within the operation budget")
        if state.can_burn_card():
            state.burn_card(deck.draw(1)[0])
            continue
        if state.can_deal_board():
            count = state.board_dealing_counts[0]
            state.deal_board("".join(deck.draw(count)))
            continue
        if state.can_deal_hole():
            state.deal_hole("".join(deck.draw(2)))
            continue
        actor = state.actor_index
        if actor is None:
            raise RuntimeError("no acting player and no automatic operation pending")
        observation = to_observation(state, actor, button_seat)
        decision: Decision = bots[actor].decide(observation)
        observation.check_action(decision.action)
        apply_action(state, decision.action, observation)
        decisions.append(
            DecisionRecord(
                hand_no=hand_no,
                seat=actor,
                street=observation.street,
                action=decision.action.value,
                reason=decision.reason,
                pot=observation.pot,
                to_call=observation.to_call,
                equity=decision.equity,
                pot_odds=decision.pot_odds,
            )
        )

    history = HandHistory.from_game_state(game, state, players=list(names))
    phh_text = history.dumps()
    replay = final_payoffs(history)
    payoffs = tuple(state.payoffs)
    if replay != list(payoffs):
        raise RuntimeError(
            f"PHH round-trip payoffs diverged: {replay} != {list(payoffs)}"
        )
    return HandRecord(
        hand_no=hand_no,
        button_seat=button_seat,
        players=tuple(names),
        payoffs=payoffs,
        decisions=tuple(decisions),
        phh_text=phh_text,
    )


def render_hand_log(record: HandRecord) -> str:
    """Deterministic one-line-per-decision rendering for a hand."""
    lines = [
        f"hand {record.hand_no} button={record.button_seat} "
        f"players={list(record.players)} payoffs={list(record.payoffs)}"
    ]
    for decision in record.decisions:
        lines.append(
            f"  {decision.street} seat={decision.seat} {decision.action} "
            f"pot={decision.pot} to_call={decision.to_call} "
            f"reason={decision.reason}"
        )
    return "\n".join(lines)
