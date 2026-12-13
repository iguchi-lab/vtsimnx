"""Unit tests for baseline comparison (no solver required)."""

from __future__ import annotations

from tests_py.perf.measure import compare_to_baseline


def _report(*cases):
    return {"schema_version": 1, "cases": list(cases)}


def test_count_regression_fails_when_ratio_exceeds():
    baseline = _report({"case": "a", "lu_factorize": 1, "aircon_recompute_count": 2, "solver_wall_ms": 10})
    current = _report({"case": "a", "lu_factorize": 4, "aircon_recompute_count": 2, "solver_wall_ms": 10})
    warnings, failures = compare_to_baseline(current, baseline)
    assert warnings == []
    assert any("LU factorize" in f for f in failures)


def test_wall_clock_regression_is_warning_only():
    baseline = _report({"case": "a", "lu_factorize": 1, "aircon_recompute_count": 0, "solver_wall_ms": 10})
    current = _report({"case": "a", "lu_factorize": 1, "aircon_recompute_count": 0, "solver_wall_ms": 30})
    warnings, failures = compare_to_baseline(current, baseline)
    assert failures == []
    assert any("solver wall time" in w for w in warnings)


def test_zero_baseline_count_fails_on_increase():
    baseline = _report({"case": "a", "lu_factorize": 0, "aircon_recompute_count": 0, "solver_wall_ms": 10})
    current = _report({"case": "a", "lu_factorize": 1, "aircon_recompute_count": 0, "solver_wall_ms": 10})
    warnings, failures = compare_to_baseline(current, baseline)
    assert any("LU factorize" in f for f in failures)
    assert warnings == []


def test_null_count_is_skipped():
    baseline = _report({"case": "a", "lu_factorize": None, "aircon_recompute_count": 0, "solver_wall_ms": 10})
    current = _report({"case": "a", "lu_factorize": None, "aircon_recompute_count": 0, "solver_wall_ms": 10})
    warnings, failures = compare_to_baseline(current, baseline)
    assert warnings == []
    assert failures == []
