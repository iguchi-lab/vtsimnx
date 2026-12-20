from __future__ import annotations

import json

import pytest

from .conftest import requires_solver
from .helpers import (
    THERMAL_GOLDEN_PATH,
    assert_all_finite,
    assert_artifact_no_nan_inf,
    assert_convergence_from_log,
    assert_energy_balance_residuals,
    assert_monotone_non_increasing,
    read_series,
    read_series_matrix,
    read_solver_log,
    run_from_raw,
)
from . import tolerances as tol


def _raw_two_layer_wall_rc_case() -> dict:
    return {
        "builder": {"surface_layer_method": "rc"},
        "simulation": {
            "index": {
                "start": "2000-01-01T00:00:00",
                "end": "2000-01-01T05:00:00",
                "timestep": 3600,
                "length": 6,
            },
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
        },
        "nodes": [
            {"key": "room", "t": 20.0, "calc_t": True},
            {"key": "outside", "t": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "calc_t": False},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {
                "key": "room->outside",
                "part": "wall",
                "area": 10.0,
                "alpha_i": 4.4,
                "alpha_o": 23.0,
                "layers": [
                    {"lambda": 0.16, "t": 0.12, "v_capa": 700000.0},
                    {"lambda": 0.04, "t": 0.05, "v_capa": 30000.0},
                ],
            }
        ],
    }


def _raw_equivalent_uvalue_case() -> dict:
    raw = {
        "builder": {"surface_layer_method": "rc"},
        "simulation": {
            "index": {
                "start": "2000-01-01T00:00:00",
                "end": "2000-01-01T05:00:00",
                "timestep": 3600,
                "length": 6,
            },
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
        },
        "nodes": [
            {"key": "room", "t": 20.0, "calc_t": True, "thermal_mass": 2.0e6},
            {"key": "outside", "t": [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], "calc_t": False},
        ],
        "ventilation_branches": [],
        "thermal_branches": [],
        "surfaces": [
            {
                "key": "room->outside",
                "part": "wall",
                "area": 10.0,
                "u_value": 0.5,
                "alpha_i": 4.4,
                "alpha_o": 23.0,
            }
        ],
    }
    return raw


@pytest.mark.physics
@requires_solver
def test_physical_golden_room_cooling_rc(solver_workdir):
    golden = json.loads(THERMAL_GOLDEN_PATH.read_text(encoding="utf-8"))
    expected = golden["two_layer_wall_rc"]["room_temperature"]

    out, art = run_from_raw(
        raw_config=_raw_two_layer_wall_rc_case(),
        run_id="physics_rc_golden",
        tmp_base_dir=solver_workdir,
        log_verbosity=1,
    )
    actual = read_series(art, out, "thermal_temperature", "room")

    assert len(actual) == len(expected)
    for a, e in zip(actual, expected):
        assert abs(a - e) <= 1e-4

    assert_monotone_non_increasing(actual)
    assert actual[-1] < actual[0]
    assert_artifact_no_nan_inf(art, out)
    assert_energy_balance_residuals(art, out, nodes=["room"])
    assert_convergence_from_log(read_solver_log(art, out), expect_thermal=True)

    for series_name in (
        "thermal_heat_rate_convection",
        "thermal_heat_rate_conduction",
        "thermal_heat_rate_capacity",
    ):
        _keys, rows = read_series_matrix(art, out, series_name)
        for t, row in enumerate(rows):
            assert_all_finite(row, label=f"{series_name}[{t}]")


@pytest.mark.physics
@requires_solver
def test_rc_uvalue_numeric_regression(solver_workdir):
    golden = json.loads(THERMAL_GOLDEN_PATH.read_text(encoding="utf-8"))
    expected = golden["equivalent_uvalue_rc_vs_response"]["room_temperature"]

    out_rc, art_rc = run_from_raw(
        raw_config=_raw_equivalent_uvalue_case(),
        run_id="equiv_rc",
        tmp_base_dir=solver_workdir,
    )

    rc = read_series(art_rc, out_rc, "thermal_temperature", "room")

    assert len(rc) == len(expected)
    for r, e in zip(rc, expected):
        assert abs(r - e) <= 1e-4

    assert_artifact_no_nan_inf(art_rc, out_rc)
    assert_energy_balance_residuals(art_rc, out_rc, nodes=["room"])
    assert_convergence_from_log(read_solver_log(art_rc, out_rc), expect_thermal=True)


@pytest.mark.physics
@requires_solver
def test_tutorial06_rc_layer_order(solver_workdir):
    """Run both notebook inputs without executing notebook code or contacting an API."""
    import ast
    from pathlib import Path

    root = Path(__file__).resolve().parents[3]
    notebook = next((root / "tutorials").glob("06_*.ipynb"))
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    source = next("".join(c["source"]) for c in cells if "".join(c["source"]).startswith("configs = "))
    configs = ast.literal_eval(source.split("=", 1)[1].strip())
    assert set(configs) == {"plywood_inside", "insulation_inside"}
    temperatures = []
    for name, raw in configs.items():
        output, artifacts = run_from_raw(raw_config=raw, run_id=name, tmp_base_dir=solver_workdir)
        values = read_series(artifacts, output, "thermal_temperature", "room")
        assert len(values) == 24
        assert_all_finite(values)
        temperatures.append(values)
    assert any(abs(a - b) > 1e-5 for a, b in zip(*temperatures))
