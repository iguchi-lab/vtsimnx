"""A warning must report over-saturation without clipping or affecting the solve."""
import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]


def test_over_saturated_boundary_and_room_are_distinguished(monkeypatch, solver_workdir):
    monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    raw = {
        "simulation": {
            "index": {"start": "2026-01-01T00:00:00", "end": "2026-01-01T02:00:00",
                      "length": 3, "timestep": 3600},
            "log": {"verbosity": 0},
        },
        "nodes": [
            {"key": "OA", "t": 10., "x": [.015, .005, .015]},
            {"key": "R", "t": 10., "x": .015, "v": 30., "calc_x": True},
            {"key": "dry", "t": 10., "x": .005},
        ],
        "ventilation_branches": [{"key": "OA->R", "vol": 0.}],
        "thermal_branches": [],
    }
    o, a = run_from_raw(raw_config=raw, run_id="supersaturation", tmp_base_dir=solver_workdir,
                        add_surface=False, add_capacity=False)
    report = o["supersaturation"]
    assert report["OA"]["steps"] == 2
    assert report["OA"]["first_step"] == 1 and report["OA"]["last_step"] == 3
    assert report["OA"]["calculated_humidity"] is False
    assert report["R"]["steps"] == 3
    assert report["R"]["calculated_humidity"] is True
    assert report["R"]["max_rh_percent"] == pytest.approx(194.5, abs=1.)
    assert "dry" not in report
    assert read_series(a, o, "humidity_x", "R") == pytest.approx([.015] * 3)
