"""Deterministic, model-guided synthetic 3-player No-Limit PHH generation.

Generated decisions are synthetic self-play labels, not observed human play.
"""

from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import replace
from hashlib import sha256
from io import BytesIO
import argparse
import json
import math
from pathlib import Path
import random
from typing import Any

from pokerkit import HandHistory

from copas.backend.tables import BIG_BLIND, STARTING_STACK_BIG_BLINDS, create_game
from copas.imitation.actions import PokerAction, action_from_pot_fraction
from copas.imitation.dataset import collect_balanced_examples, write_dataset
from copas.imitation.features import FEATURE_SIZE, encode_state
from copas.imitation.phh import TrainingExample, examples_from_history
from copas.imitation.policy import load_model

SOURCE_KIND = "synthetic_policy_pool"
GENERATOR_VERSION = "model-guided-pokerkit-v1"
MIN_EXAMPLES_PER_LABEL = 20
_PROFILE_WEIGHTS: dict[str, dict[PokerAction, float]] = {
    "baseline": {action: 1.0 for action in PokerAction},
    "conservative": {
        PokerAction.FOLD: 1.3,
        PokerAction.CHECK_CALL: 1.4,
        PokerAction.HALF_POT: 1.0,
        PokerAction.POT: 0.75,
        PokerAction.ALL_IN: 0.25,
    },
    "aggressive": {
        PokerAction.FOLD: 0.65,
        PokerAction.CHECK_CALL: 0.85,
        PokerAction.HALF_POT: 1.3,
        PokerAction.POT: 1.4,
        PokerAction.ALL_IN: 0.8,
    },
}
_PREFERRED_POT_FRACTIONS = {
    PokerAction.HALF_POT: 0.3,
    PokerAction.POT: 0.6,
    # In this project, the all_in label also covers any sizing above 0.8 pot.
    PokerAction.ALL_IN: 0.9,
}


def _dealable_cards(state: Any, rng: random.Random, count: int) -> list[str]:
    """Select explicit cards only from PokerKit's currently dealable set."""
    cards = sorted(
        {
            repr(card)
            for card in state.get_dealable_cards(warning_status=False)
        }
    )
    if len(cards) < count:
        raise RuntimeError(f"only {len(cards)} cards remain; need {count}")
    return rng.sample(cards, count)


def _legal_actions_with_targets(
    state: Any,
    actor_index: int,
) -> dict[PokerAction, int | None]:
    """Return supported legal classes and concrete legal raise-to amounts."""
    legal: dict[PokerAction, int | None] = {}
    if state.checking_or_calling_amount > 0 and state.can_fold():
        legal[PokerAction.FOLD] = None
    if state.can_check_or_call():
        legal[PokerAction.CHECK_CALL] = None

    if not state.can_complete_bet_or_raise_to():
        return legal

    minimum = int(state.min_completion_betting_or_raising_to_amount)
    maximum = int(state.max_completion_betting_or_raising_to_amount)
    if maximum < minimum:
        return legal
    if maximum - minimum > 10_000:
        raise RuntimeError("raise search range is unexpectedly large")

    pot = float(state.total_pot_amount)
    if not math.isfinite(pot) or pot <= 0:
        return legal

    best_targets: dict[PokerAction, tuple[float, int]] = {}
    for target in range(minimum, maximum + 1):
        if not state.can_complete_bet_or_raise_to(target):
            continue
        chips_to_commit = target - state.bets[actor_index]
        if chips_to_commit <= 0:
            continue
        action = action_from_pot_fraction(
            chips_to_commit / pot,
            is_all_in=chips_to_commit >= state.stacks[actor_index],
        )
        preferred_fraction = _PREFERRED_POT_FRACTIONS.get(action)
        if preferred_fraction is None:
            continue
        score = abs(chips_to_commit / pot - preferred_fraction)
        if action not in best_targets or score < best_targets[action][0]:
            best_targets[action] = (score, target)

    legal.update(
        {
            action: target
            for action, (_score, target) in best_targets.items()
        }
    )
    return legal


def _choose_action(
    model: Any,
    features: Sequence[float],
    legal_actions: Mapping[PokerAction, int | None],
    profile_name: str,
    rng: random.Random,
) -> tuple[PokerAction, int | None]:
    """Sample from teacher probabilities, reweighted by a documented style."""
    if not legal_actions:
        raise RuntimeError("PokerKit exposed no supported legal action")
    if profile_name not in _PROFILE_WEIGHTS:
        raise ValueError(f"unknown policy profile: {profile_name}")

    probabilities = model.predict_proba([features])[0]
    class_probabilities = {
        PokerAction(label): max(0.0, float(probability))
        for label, probability in zip(model.classes_, probabilities)
    }
    weights = _PROFILE_WEIGHTS[profile_name]
    # Square-root temperature and a small floor keep the synthetic pool from
    # collapsing onto one class when the teacher has no 3-player examples.
    scores = {
        action: math.sqrt(max(class_probabilities.get(action, 0.0), 0.005))
        * weights[action]
        for action in legal_actions
    }
    total = sum(scores.values())
    threshold = rng.random() * total
    for action, score in scores.items():
        threshold -= score
        if threshold <= 0:
            return action, legal_actions[action]
    action = next(reversed(scores))
    return action, legal_actions[action]


def _take_action(state: Any, action: PokerAction, target: int | None) -> None:
    if action is PokerAction.FOLD:
        state.fold()
    elif action is PokerAction.CHECK_CALL:
        state.check_or_call()
    elif target is not None:
        state.complete_bet_or_raise_to(target)
    else:
        raise RuntimeError(f"{action.value} has no concrete raise-to amount")


def _play_hand_seeded(
    hand_index: int,
    *,
    seed: int,
    model: Any,
    max_transitions: int = 1000,
) -> tuple[HandHistory, list[tuple[int, int, str, str]], list[str]]:
    """Play one 3-player hand with the caller's global random seed installed."""
    card_rng = random.Random(seed ^ (hand_index * 0x9E3779B1))
    action_rng = random.Random(seed ^ (hand_index * 0x85EBCA77) ^ 0xC0FA)
    stacks = (BIG_BLIND * STARTING_STACK_BIG_BLINDS,) * 3
    game = create_game()
    state = game(stacks, 3)
    recent_actions: list[tuple[int, PokerAction]] = []
    trace: list[tuple[int, int, str, str]] = []
    dealt_cards: list[str] = []
    profiles = tuple(
        tuple(_PROFILE_WEIGHTS)[(hand_index + seat) % len(_PROFILE_WEIGHTS)]
        for seat in range(3)
    )

    for _ in range(max_transitions):
        if not state.status:
            break
        if state.can_select_runout_count():
            state.select_runout_count(1)
        elif state.can_deal_hole():
            cards = _dealable_cards(state, card_rng, 2)
            dealt_cards.extend(cards)
            state.deal_hole("".join(cards))
        elif state.can_burn_card():
            card = _dealable_cards(state, card_rng, 1)[0]
            dealt_cards.append(card)
            state.burn_card(card)
        elif state.can_deal_board():
            board_cards = tuple(state.get_board_cards(0))
            count = 3 if not board_cards else min(5 - len(board_cards), 1)
            cards = _dealable_cards(state, card_rng, count)
            dealt_cards.extend(cards)
            state.deal_board("".join(cards))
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
            street = state.street_index
            if street is None or not 0 <= street < 4:
                raise RuntimeError(f"unsupported decision street: {street!r}")
            features = encode_state(
                state,
                actor_index,
                recent_actions,
                BIG_BLIND,
            )
            legal_actions = _legal_actions_with_targets(state, actor_index)
            profile_name = profiles[actor_index]
            action, target = _choose_action(
                model,
                features,
                legal_actions,
                profile_name,
                action_rng,
            )
            if action is PokerAction.FOLD:
                action_text = f"p{actor_index + 1} f"
            elif action is PokerAction.CHECK_CALL:
                action_text = f"p{actor_index + 1} cc"
            else:
                if target is None:
                    raise RuntimeError("betting action has no target amount")
                action_text = f"p{actor_index + 1} cbr {target}"
            trace.append((street, actor_index, action.value, action_text))
            _take_action(state, action, target)
            recent_actions.append((actor_index, action))
            del recent_actions[:-8]
    else:
        raise RuntimeError(
            f"hand {hand_index} exceeded {max_transitions} state transitions"
        )

    if state.status:
        raise RuntimeError(f"hand {hand_index} did not reach a terminal state")
    if len(dealt_cards) != len(set(dealt_cards)):
        raise RuntimeError(f"hand {hand_index} contains duplicate dealt cards")

    history = HandHistory.from_game_state(game, state)
    history.players = [f"synthetic-seat-{seat}" for seat in range(3)]
    return history, trace, list(profiles)


def _play_hand(
    hand_index: int,
    *,
    seed: int,
    model: Any,
    max_transitions: int = 1000,
) -> tuple[HandHistory, list[tuple[int, int, str, str]], list[str]]:
    """Play one reproducible hand without changing the caller's random state."""
    previous_random_state = random.getstate()
    random.seed(seed ^ (hand_index * 0xC2B2AE35))
    try:
        return _play_hand_seeded(
            hand_index,
            seed=seed,
            model=model,
            max_transitions=max_transitions,
        )
    finally:
        random.setstate(previous_random_state)


def _validate_history_trace(
    history: HandHistory,
    expected_trace: Sequence[tuple[int, int, str, str]],
    *,
    hand_id: str,
) -> list[TrainingExample]:
    if history.variant != "NT" or len(history.starting_stacks) != 3:
        raise ValueError(f"{hand_id}: expected a 3-player No-Limit hand")
    if not all(math.isfinite(float(stack)) and float(stack) > 0 for stack in history.starting_stacks):
        raise ValueError(f"{hand_id}: stacks must be finite and positive")

    hole_deals = [action for action in history.actions if action.startswith("d dh p")]
    if len(hole_deals) != 3 or any("?" in action for action in hole_deals):
        raise ValueError(f"{hand_id}: all three private hands must be known")

    examples = list(
        examples_from_history(
            history,
            hand_id=hand_id,
            source_kind=SOURCE_KIND,
        )
    )
    if len(examples) != len(expected_trace):
        raise ValueError(
            f"{hand_id}: parser yielded {len(examples)} of "
            f"{len(expected_trace)} decisions"
        )
    for example, (street, actor, label, action_text) in zip(examples, expected_trace):
        if (
            example.street != street
            or example.actor_index != actor
            or example.label.value != label
            or example.action_text != action_text
        ):
            raise ValueError(f"{hand_id}: PHH replay disagrees with generated trace")
        if len(example.features) != FEATURE_SIZE or not all(
            math.isfinite(value) for value in example.features
        ):
            raise ValueError(f"{hand_id}: invalid state features")
    return examples


def _sha256(path: Path) -> str:
    digest = sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _write_mixed_dataset(
    observed_path: Path,
    synthetic_path: Path,
    output_path: Path,
    *,
    per_stratum: int,
    seed: int,
) -> Counter[tuple[str, int, int]]:
    rows: list[dict[str, Any]] = []
    counts: Counter[tuple[str, int, int]] = Counter()
    for path, expected_source in (
        (observed_path, "observed_phh"),
        (synthetic_path, SOURCE_KIND),
    ):
        with path.open(encoding="utf-8") as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                source_kind = str(row.get("source_kind", expected_source))
                if source_kind != expected_source:
                    raise ValueError(
                        f"{path} contains source_kind {source_kind!r}; "
                        f"expected {expected_source!r}"
                    )
                player_count = int(row["player_count"])
                street = int(row["street"])
                if expected_source == "observed_phh" and player_count not in (2, 6):
                    raise ValueError("observed comparison corpus must contain only 2p/6p")
                if expected_source == SOURCE_KIND and player_count != 3:
                    raise ValueError("synthetic corpus must contain only 3p decisions")
                row["source_kind"] = source_kind
                row.setdefault("actor_index", -1)
                row.setdefault("action_text", "")
                counts[source_kind, player_count, street] += 1
                rows.append(row)

    for player_count in (2, 6):
        for street in range(4):
            if counts["observed_phh", player_count, street] != per_stratum:
                raise ValueError(
                    f"observed 2p/6p stratum {(player_count, street)} is not complete"
                )
    for street in range(4):
        if counts[SOURCE_KIND, 3, street] != per_stratum:
            raise ValueError(f"synthetic 3p street {street} is not complete")

    hand_ids_by_source = {
        source: {
            str(row["hand_id"])
            for row in rows
            if row["source_kind"] == source
        }
        for source in ("observed_phh", SOURCE_KIND)
    }
    if hand_ids_by_source["observed_phh"] & hand_ids_by_source[SOURCE_KIND]:
        raise ValueError("observed and synthetic hand IDs must not overlap")

    random.Random(seed).shuffle(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    return counts


def generate_synthetic_3p(
    model: Any,
    *,
    phh_output: Path,
    dataset_output: Path,
    manifest_output: Path,
    per_street: int = 1500,
    seed: int = 42,
    max_hands: int = 50_000,
    teacher_model_path: Path | None = None,
) -> dict[str, Any]:
    """Generate and audit a balanced 3-player synthetic PHH corpus."""
    if per_street <= 0 or max_hands <= 0:
        raise ValueError("per_street and max_hands must be positive")

    histories: list[HandHistory] = []
    traces: list[list[tuple[int, int, str, str]]] = []
    policy_profiles: list[list[str]] = []
    generated_streets: Counter[int] = Counter()
    generated_labels: Counter[str] = Counter()
    profile_counts: Counter[tuple[int, str]] = Counter()

    for hand_index in range(max_hands):
        history, trace, profiles = _play_hand(
            hand_index,
            seed=seed,
            model=model,
        )
        roundtrip_stream = BytesIO()
        history.dump(roundtrip_stream)
        roundtrip = HandHistory.loads(
            roundtrip_stream.getvalue().decode("utf-8")
        )
        _validate_history_trace(
            roundtrip,
            trace,
            hand_id=f"synthetic-hand-{hand_index}",
        )

        histories.append(history)
        traces.append(trace)
        policy_profiles.append(profiles)
        for seat, profile in enumerate(profiles):
            profile_counts[seat, profile] += 1
        for street, _actor, label, _action_text in trace:
            generated_streets[street] += 1
            generated_labels[label] += 1
        if all(generated_streets[street] >= per_street for street in range(4)):
            break
    else:
        raise RuntimeError(
            f"could not collect {per_street} decisions/street in "
            f"{max_hands} hands; counts={dict(generated_streets)}"
        )

    phh_output.parent.mkdir(parents=True, exist_ok=True)
    with phh_output.open("wb") as stream:
        HandHistory.dump_all(histories, stream)

    # Re-open the actual .phhs artifact and run the same production collector.
    examples, counts = collect_balanced_examples(
        [phh_output],
        per_stratum=per_street,
        seed=seed,
        variants=("NT",),
        player_counts=(3,),
        source_kind=SOURCE_KIND,
    )
    examples = [
        replace(
            example,
            hand_id=f"synthetic-hand-{example.hand_id.rsplit('#', 1)[-1]}",
        )
        for example in examples
    ]
    expected_counts = {(3, street): per_street for street in range(4)}
    if counts != expected_counts or len(examples) != per_street * 4:
        raise ValueError(
            f"PHH collector returned counts={dict(counts)}, expected={expected_counts}"
        )
    labels = Counter(example.label.value for example in examples)
    missing_labels = set(action.value for action in PokerAction) - labels.keys()
    if missing_labels:
        raise ValueError(f"synthetic corpus is missing labels: {sorted(missing_labels)}")
    if any(labels[label.value] < MIN_EXAMPLES_PER_LABEL for label in PokerAction):
        raise ValueError(
            f"synthetic labels need at least {MIN_EXAMPLES_PER_LABEL} each: "
            f"{dict(labels)}"
        )
    if any(
        example.player_count != 3
        or example.source_kind != SOURCE_KIND
        or example.actor_index not in (0, 1, 2)
        or not example.action_text
        for example in examples
    ):
        raise ValueError("synthetic decision provenance or actor metadata is incomplete")
    write_dataset(examples, dataset_output)

    manifest: dict[str, Any] = {
        "generator": GENERATOR_VERSION,
        "source_kind": SOURCE_KIND,
        "teacher_model": str(teacher_model_path) if teacher_model_path else None,
        "teacher_model_sha256": (
            _sha256(teacher_model_path) if teacher_model_path else None
        ),
        "seed": seed,
        "per_street_target": per_street,
        "max_hands": max_hands,
        "generated_hands": len(histories),
        "generated_decisions_by_street": {
            str(street): generated_streets[street] for street in range(4)
        },
        "selected_decisions_by_street": {
            str(street): counts[3, street] for street in range(4)
        },
        "generated_labels": dict(sorted(generated_labels.items())),
        "selected_labels": dict(sorted(labels.items())),
        "policy_profiles_per_seat": {
            f"seat-{seat}": {
                profile: profile_counts[seat, profile]
                for profile in _PROFILE_WEIGHTS
            }
            for seat in range(3)
        },
        "profile_weights": {
            profile: {
                action.value: weight for action, weight in weights.items()
            }
            for profile, weights in _PROFILE_WEIGHTS.items()
        },
        "phh_file": str(phh_output),
        "phh_sha256": _sha256(phh_output),
        "dataset_file": str(dataset_output),
        "dataset_sha256": _sha256(dataset_output),
        "decision_count": len(examples),
        "quality_checks": {
            "roundtrip_trace": "passed",
            "three_player_no_limit": "passed",
            "known_private_cards": "passed",
            "finite_positive_stacks": "passed",
            "legal_action_transitions": "passed",
            "feature_width_and_finiteness": "passed",
            "street_balance": "passed",
            "all_five_labels_minimum_support": MIN_EXAMPLES_PER_LABEL,
            "provenance": SOURCE_KIND,
        },
        "limitations": [
            "Synthetic policy outputs are not observed human decisions.",
            "There is no real 3-player No-Limit holdout for behavioral validation.",
        ],
    }
    manifest_output.parent.mkdir(parents=True, exist_ok=True)
    manifest_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return manifest


def build_mixed_dataset(
    observed_path: Path,
    synthetic_path: Path,
    output_path: Path,
    *,
    per_stratum: int = 1500,
    seed: int = 42,
) -> dict[str, Any]:
    counts = _write_mixed_dataset(
        observed_path,
        synthetic_path,
        output_path,
        per_stratum=per_stratum,
        seed=seed,
    )
    return {
        "examples": sum(counts.values()),
        "strata": {
            f"{source}:players={players}:street={street}": count
            for (source, players, street), count in sorted(counts.items())
        },
        "output": str(output_path),
        "sha256": _sha256(output_path),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--teacher-model",
        type=Path,
        default=Path("models/imitation-nt-2-6.pkl"),
    )
    parser.add_argument(
        "--phh-output",
        type=Path,
        default=Path("data/processed/synthetic-3p-nt.phhs"),
    )
    parser.add_argument(
        "--dataset-output",
        type=Path,
        default=Path("data/processed/imitation-nt-3-synthetic.jsonl"),
    )
    parser.add_argument(
        "--manifest-output",
        type=Path,
        default=Path("data/processed/synthetic-3p-manifest.json"),
    )
    parser.add_argument(
        "--observed-dataset",
        type=Path,
        default=Path("data/processed/imitation-nt-2-6.jsonl"),
    )
    parser.add_argument(
        "--mixed-output",
        type=Path,
        default=Path("data/processed/imitation-nt-2-3-6-mixed.jsonl"),
    )
    parser.add_argument("--per-street", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-hands", type=int, default=50_000)
    args = parser.parse_args()

    model = load_model(args.teacher_model)
    manifest = generate_synthetic_3p(
        model,
        phh_output=args.phh_output,
        dataset_output=args.dataset_output,
        manifest_output=args.manifest_output,
        per_street=args.per_street,
        seed=args.seed,
        max_hands=args.max_hands,
        teacher_model_path=args.teacher_model,
    )
    mixed = build_mixed_dataset(
        args.observed_dataset,
        args.dataset_output,
        args.mixed_output,
        per_stratum=args.per_street,
        seed=args.seed,
    )
    manifest["mixed_dataset"] = mixed
    args.manifest_output.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"synthetic": manifest, "mixed": mixed}, indent=2))


if __name__ == "__main__":
    main()
