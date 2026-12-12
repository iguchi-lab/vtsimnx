"""未知数ノードの初期値を配列で与えても、前の時刻の解を引き継ぐこと。

以前は calc_x / calc_c のノードに x・c を配列で与えると、solver が各時刻の先頭で
その値に戻し、毎時刻を初期値から計算し直していた（エラーも出なかった）。
"""

from __future__ import annotations

import copy

import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw


def _raw_case(length: int = 4) -> dict:
    return {
        "simulation": {
            "index": {
                "start": "2000-01-01T00:00:00",
                "end": f"2000-01-01T{length - 1:02d}:00:00",
                "timestep": 3600,
                "length": length,
            },
            "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6},
            "calc_flag": {"p": False, "t": True, "x": True, "c": True},
        },
        "nodes": [
            {"key": "outside", "t": 10.0, "x": 0.012, "c": [100.0] * length},
            {"key": "room", "calc_t": True, "calc_x": True, "calc_c": True,
             "v": 30.0, "t": 20.0, "x": 0.006, "c": 0.0, "thermal_mass": 1.0e6},
        ],
        "ventilation_branches": [
            {"key": "outside->room", "type": "fixed_flow", "vol": 30.0 / 3600.0},
            {"key": "room->outside", "type": "fixed_flow", "vol": 30.0 / 3600.0},
        ],
        "thermal_branches": [{"key": "outside->room", "type": "conductance", "conductance": 20.0}],
    }


def _run(raw: dict, run_id: str, workdir) -> tuple[list[float], list[float]]:
    out, art = run_from_raw(raw_config=raw, run_id=run_id, tmp_base_dir=workdir,
                            add_surface=False, add_capacity=True)
    assert out["status"] == "ok", out
    return (read_series(art, out, "concentration_c", "room"),
            read_series(art, out, "humidity_x", "room"))


@pytest.mark.physics
@requires_solver
def test_constant_initial_series_matches_scalar(solver_workdir):
    raw = _raw_case()
    c_scalar, x_scalar = _run(raw, "scalar", solver_workdir)

    as_array = copy.deepcopy(raw)
    room = next(n for n in as_array["nodes"] if n["key"] == "room")
    room["c"] = [0.0] * 4
    room["x"] = [0.006] * 4
    c_array, x_array = _run(as_array, "array", solver_workdir)

    assert c_array == pytest.approx(c_scalar, rel=1e-12, abs=1e-12)
    assert x_array == pytest.approx(x_scalar, rel=1e-12, abs=1e-15)
    # 状態を引き継いでいる（毎時刻リセットなら一定値のまま）
    assert c_scalar[-1] > c_scalar[0] and x_scalar[-1] > x_scalar[0]
