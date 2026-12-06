"""Deterministic extraction of a balanced PHH imitation dataset."""

from collections import Counter
from collections.abc import Iterator, Sequence
import argparse
import json
from pathlib import Path
import random
from zipfile import ZipFile

from copas.imitation.phh import TrainingExample, examples_from_phh


def _iter_phh_sources(source: Path) -> Iterator[tuple[str, str]]:
    if source.is_dir():
        for path in sorted(source.rglob("*.phh")):
            yield str(path), path.read_text(encoding="utf-8", errors="replace")
        return

    if source.suffix.lower() == ".zip":
        with ZipFile(source) as archive:
            for member in archive.infolist():
                if member.is_dir() or not member.filename.lower().endswith(".phh"):
                    continue
                with archive.open(member) as stream:
                    yield member.filename, stream.read().decode("utf-8", errors="replace")
        return

    if source.suffix.lower() == ".phh":
        yield str(source), source.read_text(encoding="utf-8", errors="replace")
        return

    raise ValueError(f"unsupported PHH source: {source}")


def collect_balanced_examples(
    sources: Sequence[Path],
    *,
    per_stratum: int = 1500,
    seed: int = 42,
) -> tuple[list[TrainingExample], Counter[tuple[int, int]]]:
    """Collect at most ``per_stratum`` examples for every (players, street)."""
    if per_stratum <= 0:
        raise ValueError("per_stratum must be positive")

    examples: list[TrainingExample] = []
    counts: Counter[tuple[int, int]] = Counter()
    strata = {(players, street) for players in (2, 3, 6) for street in range(4)}

    for source in sources:
        for member_name, text in _iter_phh_sources(source):
            hand_id = f"{source}!{member_name}"
            try:
                hand_examples = examples_from_phh(text, hand_id=hand_id)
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
            }
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", action="append", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/processed/imitation.jsonl"))
    parser.add_argument("--per-stratum", type=int, default=1500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    examples, counts = collect_balanced_examples(
        args.source,
        per_stratum=args.per_stratum,
        seed=args.seed,
    )
    write_dataset(examples, args.output)
    print(f"Wrote {len(examples)} examples to {args.output}")
    for player_count in (2, 3, 6):
        for street in range(4):
            print(f"players={player_count} street={street}: {counts[player_count, street]}")


if __name__ == "__main__":
    main()
