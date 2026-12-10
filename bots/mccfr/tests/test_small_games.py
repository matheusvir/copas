import pytest

from bots.mccfr.scripts import small_games


@pytest.mark.parametrize(
    ("game", "solver", "listed"),
    [("chess", "cfr", "kuhn, leduc"), ("kuhn", "cfr_plus", "cfr, es_mccfr, dcfr")],
)
def test_run_rejects_unknown_combination_listing_options(game, solver, listed):
    with pytest.raises(ValueError, match=listed):
        small_games.run(game, solver, iters=10, seed=0, eval_every=5)


def test_cli_rejects_unknown_game_without_writing(tmp_path, capsys):
    out = tmp_path / "out.csv"
    with pytest.raises(SystemExit) as exc:
        small_games.main(["--game", "chess", "--solver", "cfr", "--iters", "1", "--out", str(out)])
    assert exc.value.code != 0
    assert "kuhn" in capsys.readouterr().err
    assert not out.exists()


def test_kuhn_es_mccfr_regression():
    checkpoints = small_games.run("kuhn", "es_mccfr", iters=20_000, seed=0, eval_every=20_000)
    assert checkpoints[-1].nash_conv < 0.01


def test_es_mccfr_same_seed_same_result():
    first = small_games.run("kuhn", "es_mccfr", iters=5_000, seed=7, eval_every=5_000)
    second = small_games.run("kuhn", "es_mccfr", iters=5_000, seed=7, eval_every=5_000)
    assert first[-1].nash_conv == second[-1].nash_conv


def test_csv_round_trip(tmp_path):
    path = tmp_path / "curve.csv"
    checkpoints = small_games.run("kuhn", "cfr", iters=20, seed=0, eval_every=10)
    small_games.write_csv(path, {"game": "kuhn", "solver": "cfr", "seed": 0}, checkpoints)
    meta, loaded = small_games.read_csv(path)
    assert meta["solver"] == "cfr"
    assert [c.iteration for c in loaded] == [10, 20]
    assert loaded[-1].nash_conv == checkpoints[-1].nash_conv
