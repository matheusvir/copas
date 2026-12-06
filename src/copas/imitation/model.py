"""Small MLP training and grouped validation for PHH decisions."""

from collections import defaultdict
from collections.abc import Sequence
import argparse
import json
import math
from pathlib import Path
import pickle
import random

from sklearn.neural_network import MLPClassifier


def _read_dataset(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def _grouped_split(
    records: Sequence[dict[str, object]],
    *,
    validation_fraction: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if not 0 < validation_fraction < 1:
        raise ValueError("validation_fraction must be between zero and one")
    groups: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        groups[str(record["hand_id"])].append(index)
    group_ids = list(groups)
    if len(group_ids) < 2:
        raise ValueError("at least two distinct hands are required for validation")

    random.Random(seed).shuffle(group_ids)
    validation_group_count = min(
        len(group_ids) - 1,
        max(1, round(len(group_ids) * validation_fraction)),
    )
    validation_groups = set(group_ids[:validation_group_count])
    train_indices = [
        index for group_id, indices in groups.items()
        if group_id not in validation_groups
        for index in indices
    ]
    validation_indices = [
        index for group_id, indices in groups.items()
        if group_id in validation_groups
        for index in indices
    ]
    return train_indices, validation_indices


def train_mlp(
    dataset_path: Path,
    model_path: Path,
    metrics_path: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
) -> dict[str, object]:
    """Fit a compact MLP and report loss/accuracy on held-out whole hands."""
    records = _read_dataset(dataset_path)
    if not records:
        raise ValueError("the dataset is empty")

    train_indices, validation_indices = _grouped_split(
        records,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    features = [record["features"] for record in records]
    labels = [str(record["label"]) for record in records]
    training_labels = {labels[index] for index in train_indices}
    if len(training_labels) < 2:
        raise ValueError("the training split must contain at least two action classes")

    model = MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=300,
        early_stopping=True,
        random_state=seed,
    )
    model.fit(
        [features[index] for index in train_indices],
        [labels[index] for index in train_indices],
    )

    validation_features = [features[index] for index in validation_indices]
    validation_labels = [labels[index] for index in validation_indices]
    predictions = model.predict(validation_features)
    probabilities = model.predict_proba(validation_features)
    class_columns = {label: i for i, label in enumerate(model.classes_)}

    per_street: dict[str, dict[str, float | int]] = {}
    for street in range(4):
        indices = [
            i for i, record_index in enumerate(validation_indices)
            if int(records[record_index]["street"]) == street
        ]
        if not indices:
            continue
        correct = sum(predictions[i] == validation_labels[i] for i in indices)
        losses = [
            -math.log(max(float(probabilities[i][class_columns[validation_labels[i]]]), 1e-15))
            if validation_labels[i] in class_columns
            else -math.log(1e-15)
            for i in indices
        ]
        per_street[str(street)] = {
            "count": len(indices),
            "accuracy": correct / len(indices),
            "loss": sum(losses) / len(losses),
        }

    total_correct = sum(
        prediction == label for prediction, label in zip(predictions, validation_labels)
    )
    total_loss = sum(
        (
            -math.log(max(float(probabilities[i][class_columns[label]]), 1e-15))
            if label in class_columns
            else -math.log(1e-15)
        )
        for i, label in enumerate(validation_labels)
    )
    metrics: dict[str, object] = {
        "seed": seed,
        "training_examples": len(train_indices),
        "validation_examples": len(validation_indices),
        "training_hands": len({str(records[i]["hand_id"]) for i in train_indices}),
        "validation_hands": len({str(records[i]["hand_id"]) for i in validation_indices}),
        "classes": list(model.classes_),
        "accuracy": total_correct / len(validation_indices),
        "loss": total_loss / len(validation_indices),
        "per_street": per_street,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as stream:
        pickle.dump(model, stream)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/imitation.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/imitation-mlp.pkl"))
    parser.add_argument("--metrics", type=Path, default=Path("logs/imitation-metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    metrics = train_mlp(args.dataset, args.model, args.metrics, seed=args.seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
