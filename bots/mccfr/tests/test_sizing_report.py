import pytest

from bots.mccfr.scripts.sizing_report import iteration_estimate


def test_iteration_estimate_keeps_raw_and_scaled_separate():
    est = iteration_estimate(traversal_ms=1.0, bucketing_ms=3.0, capped_nodes=50, uncapped_nodes=100)
    assert est["node_ratio"] == 0.5
    assert est["raw_total_ms"] == 4.0
    assert est["scaled_traversal_ms"] == 0.5
    assert est["scaled_total_ms"] == 3.5
    assert est["raw_iters_per_hour"] == pytest.approx(900_000)
    assert est["scaled_iters_per_hour"] == pytest.approx(3.6e6 / 3.5)
