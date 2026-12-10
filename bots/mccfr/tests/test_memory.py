import pyspiel

from bots.mccfr.scripts import memory


def test_blueprint_bytes_for_ceiling():
    # 10^6 infosets x (5 float32 probabilities + int64 key) = 28 MB.
    assert memory.blueprint_bytes(10**6) == 28_000_000


def test_training_bytes_scales_with_bytes_per_infoset():
    assert memory.training_bytes(10**6, 450.0) == 450_000_000


def test_upper_bound_counts_vectors_key_and_node():
    assert memory.openspiel_upper_bound(5, key_bytes=100) == 4 * (24 + 40) + 100 + 32 + 64


def test_serialized_infostate_count_matches_leduc():
    solver = pyspiel.ExternalSamplingMCCFRSolver(pyspiel.load_game("leduc_poker"), seed=0)
    for _ in range(20_000):
        solver.run_iteration()
    count, mean_key = memory.count_serialized_infostates(solver)
    assert count == 936  # all Leduc infostates are visited by then
    assert mean_key > 0
