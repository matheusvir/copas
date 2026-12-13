import json
from io import BytesIO
from pathlib import Path
from zipfile import ZipFile

import pytest
from pokerkit import HandHistory

from copas.imitation.actions import PokerAction
from copas.imitation.dataset import collect_balanced_examples, write_dataset
from copas.imitation.model import _grouped_split, train_mlp
from copas.imitation.policy import load_model, predict_legal_action


def test_dataset_collection_balances_player_count_and_street(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "three_player.phh"
    examples, counts = collect_balanced_examples(
        [fixture],
        per_stratum=1,
        seed=7,
    )

    assert counts[3, 0] == 1
    assert counts[3, 1] == 1
    assert len(examples) == 2

    output = tmp_path / "dataset.jsonl"
    write_dataset(examples, output)
    rows = [json.loads(line) for line in output.read_text().splitlines()]
    assert len(rows) == 2
    assert {row["hand_id"] for row in rows} == {f"{fixture}!{fixture}#0"}


def test_dataset_reads_phh_members_directly_from_zip(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "three_player.phh"
    archive_path = tmp_path / "fixture.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(fixture, "hands/example.phh")

    examples, counts = collect_balanced_examples(
        [archive_path],
        per_stratum=1,
    )

    assert len(examples) == 2
    assert counts[3, 0] == counts[3, 1] == 1
    assert all(str(archive_path) in example.hand_id for example in examples)


def test_dataset_reads_multiple_histories_from_phhs_member(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "three_player.phh"
    history = HandHistory.loads(fixture.read_text())
    contents = BytesIO()
    HandHistory.dump_all([history, history], contents)
    archive_path = tmp_path / "multi.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.writestr("hands/multi.phhs", contents.getvalue())

    examples, counts = collect_balanced_examples(
        [archive_path],
        per_stratum=1,
    )

    assert len(examples) == 2
    assert counts[3, 0] == counts[3, 1] == 1
    assert all("#0" in example.hand_id for example in examples)


def test_zip_path_filters_and_order_prioritize_requested_sources(tmp_path: Path) -> None:
    fixture = Path(__file__).parent / "fixtures" / "three_player.phh"
    archive_path = tmp_path / "ordered.zip"
    with ZipFile(archive_path, "w") as archive:
        archive.write(fixture, "nolimit/example.phh")
        archive.write(fixture, "pluribus/example.phh")

    examples, _ = collect_balanced_examples(
        [archive_path],
        per_stratum=1,
        player_counts=(3,),
        path_contains=("pluribus", "nolimit"),
    )

    assert examples
    assert all("pluribus/" in example.hand_id for example in examples)


def test_grouped_validation_keeps_each_hand_in_one_split() -> None:
    records = [
        {"hand_id": f"hand-{hand}", "label": "call"}
        for hand in range(10)
        for _ in range(3)
    ]

    train_indices, validation_indices = _grouped_split(
        records,
        validation_fraction=0.2,
        seed=42,
    )
    train_hands = {records[i]["hand_id"] for i in train_indices}
    validation_hands = {records[i]["hand_id"] for i in validation_indices}

    assert train_hands.isdisjoint(validation_hands)
    assert len(validation_hands) == 2


def test_mlp_trains_and_writes_validation_metrics(tmp_path: Path) -> None:
    dataset = tmp_path / "examples.jsonl"
    model_path = tmp_path / "model.pkl"
    metrics_path = tmp_path / "metrics.json"
    with dataset.open("w", encoding="utf-8") as stream:
        for hand in range(20):
            for label, value in (("check_call", 0.0), ("fold", 1.0)):
                stream.write(json.dumps({
                    "features": [value, float(hand % 2), 1.0],
                    "label": label,
                    "player_count": 3,
                    "street": hand % 4,
                    "hand_id": f"hand-{hand}",
                }) + "\n")

    metrics = train_mlp(dataset, model_path, metrics_path, seed=5)

    assert model_path.is_file()
    assert metrics_path.is_file()
    assert metrics["training_hands"] == 16
    assert metrics["validation_hands"] == 4
    assert metrics["validation_examples"] == 8
    assert 0 <= metrics["accuracy"] <= 1
    assert json.loads(metrics_path.read_text())["classes"] == ["check_call", "fold"]
    loaded_model = load_model(model_path)
    action = predict_legal_action(
        loaded_model,
        [0.0, 0.0, 1.0],
        [PokerAction.CHECK_CALL, PokerAction.FOLD],
    )
    assert action in {PokerAction.CHECK_CALL, PokerAction.FOLD}


def test_grouped_validation_rejects_invalid_fraction() -> None:
    with pytest.raises(ValueError):
        _grouped_split(
            [{"hand_id": "one"}, {"hand_id": "two"}],
            validation_fraction=1,
            seed=1,
        )
