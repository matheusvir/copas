"""Small MLP training and grouped validation for PHH decisions."""

from collections import Counter, defaultdict
from collections.abc import Sequence
import argparse
import json
import math
from pathlib import Path
import pickle
import random

from sklearn.neural_network import MLPClassifier

from copas.imitation.policy import (
    ROUTED_MODEL_ARTIFACT_TYPE,
    RoutedImitationModel,
)


def _read_dataset(path: Path) -> list[dict[str, object]]:
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    for record in records:
        record.setdefault("source_kind", "observed_phh")
    return records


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


def _fit_model(
    records: Sequence[dict[str, object]],
    *,
    seed: int,
) -> MLPClassifier:
    labels = [str(record["label"]) for record in records]
    if len(set(labels)) < 2:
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
        [record["features"] for record in records],
        labels,
    )
    return model


def _evaluate_model(
    model: MLPClassifier,
    records: Sequence[dict[str, object]],
) -> dict[str, object]:
    if not records:
        raise ValueError("evaluation data must not be empty")

    features = [record["features"] for record in records]
    labels = [str(record["label"]) for record in records]
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)
    class_columns = {label: i for i, label in enumerate(model.classes_)}

    def summarize(indices: Sequence[int]) -> dict[str, float | int]:
        if not indices:
            return {"count": 0, "accuracy": 0.0, "loss": 0.0}
        correct = sum(predictions[i] == labels[i] for i in indices)
        losses = [
            -math.log(
                max(
                    float(probabilities[i][class_columns[labels[i]]]),
                    1e-15,
                )
            )
            if labels[i] in class_columns
            else -math.log(1e-15)
            for i in indices
        ]
        return {
            "count": len(indices),
            "accuracy": correct / len(indices),
            "loss": sum(losses) / len(losses),
        }

    all_indices = list(range(len(records)))
    per_street = {
        str(street): summarize(
            [
                i
                for i, record in enumerate(records)
                if int(record["street"]) == street
            ]
        )
        for street in range(4)
        if any(int(record["street"]) == street for record in records)
    }
    player_counts = sorted({int(record["player_count"]) for record in records})
    per_player_count = {
        str(players): summarize(
            [
                i
                for i, record in enumerate(records)
                if int(record["player_count"]) == players
            ]
        )
        for players in player_counts
    }
    per_player_count_street = {
        f"{players}:{street}": summarize(
            [
                i
                for i, record in enumerate(records)
                if int(record["player_count"]) == players
                and int(record["street"]) == street
            ]
        )
        for players in player_counts
        for street in range(4)
        if any(
            int(record["player_count"]) == players
            and int(record["street"]) == street
            for record in records
        )
    }
    by_source = sorted({str(record["source_kind"]) for record in records})
    per_source_kind = {
        source: summarize(
            [
                i
                for i, record in enumerate(records)
                if str(record["source_kind"]) == source
            ]
        )
        for source in by_source
    }
    overall = summarize(all_indices)
    return {
        "examples": len(records),
        "hands": len({str(record["hand_id"]) for record in records}),
        "classes": list(model.classes_),
        **overall,
        "per_street": per_street,
        "per_player_count": per_player_count,
        "per_player_count_street": per_player_count_street,
        "per_source_kind": per_source_kind,
    }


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
    training_records = [records[index] for index in train_indices]
    validation_records = [records[index] for index in validation_indices]
    model = _fit_model(training_records, seed=seed)
    validation_metrics = _evaluate_model(model, validation_records)
    metrics: dict[str, object] = {
        "seed": seed,
        "training_examples": len(train_indices),
        "validation_examples": len(validation_indices),
        "training_hands": len({str(records[i]["hand_id"]) for i in train_indices}),
        "validation_hands": len({str(records[i]["hand_id"]) for i in validation_indices}),
        "training_sources": dict(
            Counter(str(record["source_kind"]) for record in training_records)
        ),
        **validation_metrics,
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as stream:
        pickle.dump(model, stream)
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return metrics


def compare_mixed_training(
    observed_dataset_path: Path,
    synthetic_dataset_path: Path,
    model_path: Path,
    candidate_model_path: Path,
    metrics_path: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
    per_stratum: int = 1500,
) -> dict[str, object]:
    """Compare observed-only and mixed training on identical observed hands.

    The candidate is accepted only if aggregate observed accuracy and log-loss
    do not regress and each observed player-count/street accuracy falls by no
    more than 2 percentage points (log-loss by no more than 0.03).
    """
    observed = _read_dataset(observed_dataset_path)
    synthetic = _read_dataset(synthetic_dataset_path)
    if not observed or not synthetic:
        raise ValueError("observed and synthetic datasets must both be non-empty")

    observed_counts = Counter(
        (int(record["player_count"]), int(record["street"]))
        for record in observed
    )
    synthetic_counts = Counter(
        (int(record["player_count"]), int(record["street"]))
        for record in synthetic
    )
    if any(int(record["player_count"]) not in (2, 6) for record in observed):
        raise ValueError("the observed dataset must contain only 2p/6p examples")
    if any(
        str(record["source_kind"]) != "synthetic_policy_pool"
        or int(record["player_count"]) != 3
        for record in synthetic
    ):
        raise ValueError("synthetic training data must be explicitly labeled 3p")
    expected_observed = {
        (players, street): per_stratum
        for players in (2, 6)
        for street in range(4)
    }
    expected_synthetic = {(3, street): per_stratum for street in range(4)}
    if observed_counts != expected_observed:
        raise ValueError(
            f"observed strata {dict(observed_counts)} do not match "
            f"{dict(expected_observed)}"
        )
    if synthetic_counts != expected_synthetic:
        raise ValueError(
            f"synthetic strata {dict(synthetic_counts)} do not match "
            f"{dict(expected_synthetic)}"
        )

    observed_train_indices, observed_validation_indices = _grouped_split(
        observed,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    synthetic_train_indices, synthetic_validation_indices = _grouped_split(
        synthetic,
        validation_fraction=validation_fraction,
        seed=seed + 1,
    )
    observed_train = [observed[index] for index in observed_train_indices]
    observed_validation = [
        observed[index] for index in observed_validation_indices
    ]
    synthetic_train = [synthetic[index] for index in synthetic_train_indices]
    synthetic_validation = [
        synthetic[index] for index in synthetic_validation_indices
    ]

    baseline_model = _fit_model(observed_train, seed=seed)
    mixed_model = _fit_model(observed_train + synthetic_train, seed=seed)
    baseline_metrics = _evaluate_model(baseline_model, observed_validation)
    mixed_observed_metrics = _evaluate_model(mixed_model, observed_validation)
    mixed_synthetic_metrics = _evaluate_model(mixed_model, synthetic_validation)

    checks: dict[str, bool] = {
        "aggregate_accuracy_non_regression": (
            float(mixed_observed_metrics["accuracy"])
            >= float(baseline_metrics["accuracy"])
        ),
        "aggregate_loss_non_regression": (
            float(mixed_observed_metrics["loss"])
            <= float(baseline_metrics["loss"])
        ),
    }
    baseline_cells = baseline_metrics["per_player_count_street"]
    mixed_cells = mixed_observed_metrics["per_player_count_street"]
    for cell, baseline_cell in baseline_cells.items():
        mixed_cell = mixed_cells.get(cell)
        if mixed_cell is None:
            checks[f"cell_{cell}_present"] = False
            continue
        checks[f"cell_{cell}_accuracy_non_inferior"] = (
            float(mixed_cell["accuracy"])
            >= float(baseline_cell["accuracy"]) - 0.02
        )
        checks[f"cell_{cell}_loss_non_inferior"] = (
            float(mixed_cell["loss"])
            <= float(baseline_cell["loss"]) + 0.03
        )
    passed = all(checks.values())

    candidate_model_path.parent.mkdir(parents=True, exist_ok=True)
    with candidate_model_path.open("wb") as stream:
        pickle.dump(mixed_model, stream)
    if passed:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as stream:
            pickle.dump(mixed_model, stream)

    metrics: dict[str, object] = {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "observed_train_examples": len(observed_train),
        "observed_validation_examples": len(observed_validation),
        "synthetic_train_examples": len(synthetic_train),
        "synthetic_validation_examples": len(synthetic_validation),
        "observed_validation_hands": len(
            {str(record["hand_id"]) for record in observed_validation}
        ),
        "synthetic_validation_hands": len(
            {str(record["hand_id"]) for record in synthetic_validation}
        ),
        "baseline_observed_validation": baseline_metrics,
        "mixed_observed_validation": mixed_observed_metrics,
        "mixed_synthetic_validation": mixed_synthetic_metrics,
        "non_regression_gate": {
            "passed": passed,
            "checks": checks,
            "margins": {
                "aggregate_accuracy_drop": 0.0,
                "aggregate_loss_increase": 0.0,
                "per_player_count_street_accuracy_drop": 0.02,
                "per_player_count_street_loss_increase": 0.03,
            },
        },
        "candidate_model": str(candidate_model_path),
        "accepted_model": str(model_path) if passed else None,
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def train_routed_mlp(
    observed_dataset_path: Path,
    synthetic_dataset_path: Path,
    model_path: Path,
    candidate_model_path: Path,
    metrics_path: Path,
    *,
    validation_fraction: float = 0.2,
    seed: int = 42,
    per_stratum: int = 1500,
) -> dict[str, object]:
    """Train an observed-domain fallback plus an isolated synthetic N=3 model."""
    observed = _read_dataset(observed_dataset_path)
    synthetic = _read_dataset(synthetic_dataset_path)
    if not observed or not synthetic:
        raise ValueError("observed and synthetic datasets must both be non-empty")
    if any(int(record["player_count"]) not in (2, 6) for record in observed):
        raise ValueError("the observed dataset must contain only 2p/6p examples")
    if any(
        str(record["source_kind"]) != "synthetic_policy_pool"
        or int(record["player_count"]) != 3
        for record in synthetic
    ):
        raise ValueError("synthetic training data must be explicitly labeled 3p")

    observed_counts = Counter(
        (int(record["player_count"]), int(record["street"]))
        for record in observed
    )
    synthetic_counts = Counter(
        (int(record["player_count"]), int(record["street"]))
        for record in synthetic
    )
    expected_observed = {
        (players, street): per_stratum
        for players in (2, 6)
        for street in range(4)
    }
    expected_synthetic = {(3, street): per_stratum for street in range(4)}
    if observed_counts != expected_observed or synthetic_counts != expected_synthetic:
        raise ValueError(
            "routed training requires complete 2p/6p observed and 3p synthetic strata"
        )

    observed_train_indices, observed_validation_indices = _grouped_split(
        observed,
        validation_fraction=validation_fraction,
        seed=seed,
    )
    synthetic_train_indices, synthetic_validation_indices = _grouped_split(
        synthetic,
        validation_fraction=validation_fraction,
        seed=seed + 1,
    )
    observed_train = [observed[index] for index in observed_train_indices]
    observed_validation = [
        observed[index] for index in observed_validation_indices
    ]
    synthetic_train = [synthetic[index] for index in synthetic_train_indices]
    synthetic_validation = [
        synthetic[index] for index in synthetic_validation_indices
    ]

    fallback_model = _fit_model(observed_train, seed=seed)
    specialist_model = _fit_model(synthetic_train, seed=seed)
    routed_model = RoutedImitationModel(
        fallback_model,
        {3: specialist_model},
    )
    fallback_observed_metrics = _evaluate_model(
        fallback_model,
        observed_validation,
    )
    routed_observed_metrics = _evaluate_model(
        routed_model,  # type: ignore[arg-type]
        observed_validation,
    )
    fallback_synthetic_metrics = _evaluate_model(
        fallback_model,
        synthetic_validation,
    )
    specialist_synthetic_metrics = _evaluate_model(
        specialist_model,
        synthetic_validation,
    )

    probability_routes_identical = all(
        [
            float(a) == float(b)
            for a, b in zip(
                fallback_model.predict_proba([record["features"]])[0],
                routed_model.predict_proba([record["features"]])[0],
            )
        ]
        for record in observed_validation
    )
    checks = {
        "observed_predictions_identical_to_fallback": probability_routes_identical,
        "3p_loss_within_0_03_of_bootstrap_teacher": (
            float(specialist_synthetic_metrics["loss"])
            <= float(fallback_synthetic_metrics["loss"]) + 0.03
        ),
    }
    passed = all(checks.values())

    artifact = {
        "artifact_type": ROUTED_MODEL_ARTIFACT_TYPE,
        "fallback_model": fallback_model,
        "player_count_models": {3: specialist_model},
    }
    candidate_model_path.parent.mkdir(parents=True, exist_ok=True)
    with candidate_model_path.open("wb") as stream:
        pickle.dump(artifact, stream)
    if passed:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        with model_path.open("wb") as stream:
            pickle.dump(artifact, stream)

    metrics: dict[str, object] = {
        "seed": seed,
        "validation_fraction": validation_fraction,
        "observed_train_examples": len(observed_train),
        "observed_validation_examples": len(observed_validation),
        "synthetic_train_examples": len(synthetic_train),
        "synthetic_validation_examples": len(synthetic_validation),
        "observed_validation_hands": len(
            {str(record["hand_id"]) for record in observed_validation}
        ),
        "synthetic_validation_hands": len(
            {str(record["hand_id"]) for record in synthetic_validation}
        ),
        "fallback_observed_validation": fallback_observed_metrics,
        "routed_observed_validation": routed_observed_metrics,
        "fallback_synthetic_validation": fallback_synthetic_metrics,
        "specialist_synthetic_validation": specialist_synthetic_metrics,
        "quality_gate": {
            "passed": passed,
            "checks": checks,
            "scope": (
                "N=2/6 routed probabilities are exactly preserved; N=3 held-out "
                "synthetic log-loss may be at most 0.03 above the bootstrap teacher"
            ),
        },
        "candidate_model": str(candidate_model_path),
        "accepted_model": str(model_path) if passed else None,
        "limitations": [
            "Synthetic validation measures agreement with the generated policy pool, not human 3-player behavior.",
        ],
    }
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    metrics_path.write_text(
        json.dumps(metrics, indent=2) + "\n",
        encoding="utf-8",
    )
    return metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/processed/imitation.jsonl"))
    parser.add_argument("--model", type=Path, default=Path("models/imitation-mlp.pkl"))
    parser.add_argument("--metrics", type=Path, default=Path("logs/imitation-metrics.json"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--compare-observed", type=Path)
    parser.add_argument("--synthetic", type=Path)
    parser.add_argument(
        "--candidate-model",
        type=Path,
        default=Path("models/imitation-nt-2-3-6-candidate.pkl"),
    )
    parser.add_argument("--route-observed", type=Path)
    parser.add_argument("--route-synthetic", type=Path)
    parser.add_argument(
        "--route-candidate-model",
        type=Path,
        default=Path("models/imitation-nt-2-3-6-routed-candidate.pkl"),
    )
    args = parser.parse_args()
    if args.route_synthetic is not None:
        if args.route_observed is None:
            parser.error("--route-synthetic requires --route-observed")
        metrics = train_routed_mlp(
            args.route_observed,
            args.route_synthetic,
            args.model,
            args.route_candidate_model,
            args.metrics,
            seed=args.seed,
        )
        print(json.dumps(metrics, indent=2))
        if not metrics["quality_gate"]["passed"]:
            raise SystemExit(2)
        return
    if args.route_observed is not None:
        parser.error("--route-observed requires --route-synthetic")
    if args.synthetic is not None:
        if args.compare_observed is None:
            parser.error("--synthetic requires --compare-observed")
        metrics = compare_mixed_training(
            args.compare_observed,
            args.synthetic,
            args.model,
            args.candidate_model,
            args.metrics,
            seed=args.seed,
        )
        print(json.dumps(metrics, indent=2))
        if not metrics["non_regression_gate"]["passed"]:
            raise SystemExit(2)
        return
    if args.compare_observed is not None:
        parser.error("--compare-observed requires --synthetic")
    metrics = train_mlp(args.dataset, args.model, args.metrics, seed=args.seed)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
