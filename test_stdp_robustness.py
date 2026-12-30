"""Regression check for the exact isolated pair-update rule across a bounded sweep."""
from examples.stdp_robustness import run_cases


def test_isolated_pair_trace_update_robustness():
    rows = run_cases()
    assert len(rows) == 792
    assert sum(row[4] > 0 for row in rows) == 296
    assert sum(row[4] < 0 for row in rows) == 296
    assert sum(row[4] == 0 for row in rows) == 200
    assert max(row[-1] for row in rows) <= 1e-12
