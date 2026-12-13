"""Deterministic extraction of a balanced PHH imitation dataset."""

from collections import Counter
from collections.abc import Iterator, Sequence
import argparse
from io import BytesIO
import json
from pathlib import Path
import random
from typing import BinaryIO
from zipfile import ZipFile

from pokerkit import HandHistory

from copas.imitation.phh import TrainingExample, examples_from_history


def _histories_from_stream(stream: BinaryIO, suffix: str) -> Iterator[HandHistory]:
    if suffix.lower() == ".phh":
        yield HandHistory.loads(stream.read().decode("utf-8", errors="replace"))
    else:
        yield from HandHistory.load_all(stream)


def _matches_path_filter(path: str, path_contains: Sequence[str]) -> bool:
    return not path_contains or any(
        fragment.casefold() in path.casefold()
        for fragment in path_contains
    )


def _path_priority(path: str, path_contains: Sequence[str]) -> int:
    lowered_path = path.casefold()
    return next(
        (
            index
            for index, fragment in enumerate(path_contains)
            if fragment.casefold() in lowered_path
        ),
        len(path_contains),
    )


def _iter_phh_sources(
    source: Path,
    *,
    path_contains: Sequence[str] = (),
) -> Iterator[tuple[str, int, HandHistory]]:
    if source.is_dir():
        paths = sorted(
            path for path in source.rglob("*")
            if path.is_file() and path.suffix.lower() in {".phh", ".phhs"}
        )
        for path in paths:
            if not _matches_path_filter(str(path), path_contains):
                continue
            try:
                with path.open("rb") as stream:
                    for index, history in enumerate(
                        _histories_from_stream(stream, path.suffix)
                    ):
                        yield str(path), index, history
            except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                continue
        return

    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            members = [
                member
                for member in archive.infolist()
                if not member.is_dir()
                and Path(member.filename).suffix.lower() in {".phh", ".phhs"}
                and _matches_path_filter(member.filename, path_contains)
            ]
            members.sort(
                key=lambda member: _path_priority(member.filename, path_contains)
            )
            for member in members:
                suffix = Path(member.filename).suffix.lower()
                try:
                    with archive.open(member) as stream:
                        for index, history in enumerate(
                            _histories_from_stream(stream, suffix)
                        ):
                            yield member.filename, index, history
                except (ValueError, KeyError, TypeError, UnicodeDecodeError):
                    continue
        return

    if source.suffix.lower() in {".phh", ".phhs"}:
        if not _matches_path_filter(str(source), path_contains):
            return
        try:
            with source.open("rb") as stream:
                for index, history in enumerate(
                    _histories_from_stream(stream, source.suffix)
                ):
                    yield str(source), index, history
        except (ValueError, KeyError, TypeError, UnicodeDecodeError):
            return
        return

    raise ValueError(f"unsupported PHH source: {source}")


def collect_balanced_examples(
    sources: Sequence[Path],
    *,
    per_stratum: int = 1500,
    seed: int = 42,
    variants: Sequence[str] = ("NT",),
    player_counts: Sequence[int] = (2, 3, 6),
    path_contains: Sequence[str] = (),
    source_kind: str = "observed_phh",
) -> tuple[list[TrainingExample], Counter[tuple[int, int]]]:
    """Collect a capped, variant-filtered sample for every (players, street)."""
    if per_stratum <= 0:
        raise ValueError("per_stratum must be positive")
    if not variants:
        raise ValueError("at least one PHH variant must be selected")
    if not player_counts or any(count not in (2, 3, 6) for count in player_counts):
        raise ValueError("player_counts must contain one or more of 2, 3, and 6")

    examples: list[TrainingExample] = []
    counts: Counter[tuple[int, int]] = Counter()
    strata = {
        (players, street)
        for players in player_counts
        for street in range(4)
    }

    for source in sources:
        for member_name, hand_index, history in _iter_phh_sources(
            source,
            path_contains=path_contains,
        ):
            if history.variant not in variants:
                continue
            hand_id = f"{source}!{member_name}#{hand_index}"
            try:
                hand_examples = examples_from_history(
                    history,
                    hand_id=hand_id,
                    source_kind=source_kind,
                )
                for example in hand_examples:
                    key = (example.player_count, example.street)
                    if key in strata and counts[key] < per_stratum:
                        examples.append(example)
                        counts[key] += 1
            except (ValueError, KeyError, TypeError):
                # The corpus contains variants and occasionally incomplete PHH.
                continue

            if all(counts[key] >= per_stratum for key in strata):
                break
        if all(counts[key] >= per_stratum for key in strata):
            break

    random.Random(seed).shuffle(examples)
    return examples, counts


def write_dataset(examples: Sequence[TrainingExample], output: Path) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        for example in examples:
            row = {
                "features": example.features,
                "label": example.label.value,
                "player_count": example.player_count,
                "street": example.street,
                "hand_id": example.hand_id,
                "actor_index": example.actor_index,
                "action_text": example.action_text,
                "source_kind": example.source_kind,
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/imitation.jsonl"))
    parser.add_argument("--per-stratum", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--variant", action="append", dest="variants")
    parser.add_argument("--players", action="append", type=int, dest="player_counts")
    parser.add_argument("--path-contains", action="append", default=[])
    parser.add_argument(
        "--source-kind",
        choices=("observed_phh", "synthetic_policy_pool"),
        default="observed_phh",
    )
    args = parser.parse_args()

    examples, counts = collect_balanced_examples(
        args.source,
        per_stratum=args.per_stratum,
        seed=args.seed,
        variants=args.variants or ["NT"],
        player_counts=args.player_counts or [2, 3, 6],
        path_contains=args.path_contains,
        source_kind=args.source_kind,
    )
    write_dataset(examples, args.output)
    print(f"Wrote {len(examples)} examples to {args.output}")
    for player_count in (2, 3, 6):
        for street in range(4):
            print(f"players={player_count} street={street}: {counts[player_count, street]}")


if __name__ == "__main__":
    main()
