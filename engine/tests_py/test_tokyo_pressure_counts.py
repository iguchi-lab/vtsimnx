"""Verify zero Ceres usage independently of time-series equality."""
import importlib.util
from pathlib import Path

import pytest

script = Path(__file__).resolve().parents[2] / "scripts/paired_tokyo.py"
spec = importlib.util.spec_from_file_location("paired_tokyo", script)
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)


def counts(**overrides):
    return dict({"pressure_solve_calls": 8, "pressure_ceres_calls": 0,
                 "pressure_ceres_refinement": 0, "pressure_ceres_after_newton": 0,
                 "pressure_ceres_other": 0}, **overrides)


def test_native_backend_without_legacy_counters():
    metrics = {"pressure_solver": "native", "pressure_solve_calls": 8}
    assert paired.pressure_counts(metrics, require_no_ceres=True) == {"pressure_solve_calls": 8}
    with pytest.raises(ValueError):
        paired.pressure_counts(dict(metrics, pressure_solve_calls=-1))


def test_pre_instrumentation_baseline():
    metrics = {"pressure_solve_calls": 8, "pressure_ceres_iterations": 0}
    assert paired.pressure_counts(metrics) is None
    with pytest.raises(ValueError, match="lacks"):
        paired.pressure_counts(metrics, require_no_ceres=True)


def test_multiple_dispatches_and_zero_calls():
    assert paired.pressure_counts(counts(), require_no_ceres=True) == counts()
    metrics = counts(pressure_ceres_calls=10, pressure_ceres_refinement=6,
                     pressure_ceres_after_newton=1, pressure_ceres_other=1)
    assert paired.pressure_counts(metrics) == metrics
    with pytest.raises(ValueError, match="used Ceres"):
        paired.pressure_counts(metrics, require_no_ceres=True)


@pytest.mark.parametrize("metrics", [
    {"pressure_ceres_calls": 0}, counts(pressure_ceres_calls=False),
    counts(pressure_ceres_other=-1), counts(pressure_ceres_calls=1),
    counts(pressure_ceres_refinement=1),
    counts(pressure_ceres_refinement=2, pressure_ceres_calls=1),
    counts(pressure_ceres_after_newton=9, pressure_ceres_calls=9),
])
def test_invalid_counters(metrics):
    with pytest.raises(ValueError):
        paired.pressure_counts(metrics)
