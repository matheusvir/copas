"""Seeded imitation-vs-random smoke hand with a local PHH artifact."""

import argparse
from pathlib import Path
import random
from typing import Any

from pokerkit import HandHistory

from copas.backend.tables import BIG_BLIND, MAX_PLAYERS, MIN_PLAYERS, STARTING_STACK_BIG_BLINDS
from copas.backend.tables import create_game
from copas.imitation.actions import PokerAction
from copas.imitation.features import encode_state
from copas.imitation.policy import load_model, predict_legal_action


def _legal_passive_actions(state: Any) -> list[PokerAction]:
    legal = []
    if state.checking_or_calling_amount > 0 and state.can_fold():
        legal.append(PokerAction.FOLD)
    if state.can_check_or_call():
        legal.append(PokerAction.CHECK_CALL)
    if not legal:
        raise RuntimeError("PokerKit reported no supported legal action")
    return legal


def run_smoke_hand(
    model: Any,
    *,
    player_count: int,
    seed: int,
    output: Path,
) -> dict[str, object]:
    """Play a no-raise hand: the MLP plays seat 0 against random callers."""
    if not MIN_PLAYERS <= player_count <= MAX_PLAYERS:
        raise ValueError("player_count must be between 2 and 6")

    previous_rng_state = random.getstate()
    random.seed(seed)
    try:
        game = create_game()
        starting_stacks = (BIG_BLIND * STARTING_STACK_BIG_BLINDS,) * player_count
        state = game(starting_stacks, player_count)
        recent_actions: list[tuple[int, PokerAction]] = []
        decisions = 0
        imitation_decisions = 0

        for _ in range(500):
            if not state.status:
                break
            if state.can_burn_card():
                state.burn_card("??")
            elif state.can_select_runout_count():
                state.select_runout_count()
            elif state.can_deal_hole():
                state.deal_hole()
            elif state.can_deal_board():
                state.deal_board()
            elif state.can_show_or_muck_hole_cards(()):
                state.show_or_muck_hole_cards(())
            elif state.can_kill_hand():
                state.kill_hand()
            elif state.can_push_chips():
                state.push_chips()
            elif state.can_pull_chips():
                state.pull_chips()
            else:
                actor_index = state.actor_index
                if actor_index is None:
                    raise RuntimeError("PokerKit has no actor for a pending decision")
                legal_actions = _legal_passive_actions(state)
                if actor_index == 0:
                    features = encode_state(
                        state,
                        actor_index,
                        recent_actions,
                        BIG_BLIND,
                    )
                    action = predict_legal_action(model, features, legal_actions)
                    imitation_decisions += 1
                else:
                    action = random.choice(legal_actions)

                if action is PokerAction.FOLD:
                    state.fold()
                else:
                    state.check_or_call()
                recent_actions.append((actor_index, action))
                del recent_actions[:-8]
                decisions += 1
        else:
            raise RuntimeError("smoke hand exceeded 500 state transitions")

        history = HandHistory.from_game_state(game, state)
        history.players = [f"seat-{index}" for index in range(player_count)]
        output.parent.mkdir(parents=True, exist_ok=True)
        with output.open("wb") as stream:
            history.dump(stream)

        return {
            "players": player_count,
            "seed": seed,
            "decisions": decisions,
            "imitation_decisions": imitation_decisions,
            "final_stacks": tuple(state.stacks),
            "phh": str(output),
        }
    finally:
        random.setstate(previous_rng_state)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("models/imitation-mlp.pkl"))
    parser.add_argument(
        "--players",
        type=int,
        choices=range(MIN_PLAYERS, MAX_PLAYERS + 1),
        default=6,
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    output = args.output or Path(f"data/processed/imitation-smoke-{args.players}.phh")
    result = run_smoke_hand(
        load_model(args.model),
        player_count=args.players,
        seed=args.seed,
        output=output,
    )
    print(result)


if __name__ == "__main__":
    main()
