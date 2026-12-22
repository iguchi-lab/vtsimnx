"""A heating load increase must update the fan before accepting a thermal candidate."""
from pathlib import Path
import os

import pytest

from app.builder import build_config
import app.solver_runner as sr
from tests_py.physics.helpers import assert_final_ptx_steps, read_series


@pytest.fixture
def heating_solver(tmp_path, monkeypatch):
    binary = Path(os.environ.get("VTSIMNX_TEST_SOLVER", str(sr.SOLVER_EXE))).resolve()
    if not binary.is_file():
        pytest.skip("solver binary not found")
    monkeypatch.setattr(sr, "SOLVER_EXE", binary)
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)


def heating_fan_case(restart=False):
    # First reach the minimum fan speed at a 350 W load, then demand 7 kW.
    # The old ordering tried to heat at that stale low speed and exceeded 120 C.
    outside = [19.0, 21.0, 0.0] if restart else [19.0, 0.0]
    modes = ["HEATING", "OFF", "HEATING"] if restart else ["HEATING"] * 2
    return {
        "simulation": {
            "index": {"start": "2026-01-01T00:00:00",
                      "end": f"2026-01-01T{len(outside)-1:02d}:00:00",
                      "length": len(outside), "timestep": 3600},
            "calc_flag": {"p": True, "t": True, "x": False, "c": False},
            "tolerance": {"ventilation": 1e-5, "thermal": 1e-3, "convergence": 1e-3},
            "ventilation_balance": "volume",
            "log": {"verbosity": 1},
        },
        "nodes": [{"key": "outside", "t": outside},
                  {"key": "room", "t": 20.0, "calc_t": True}],
        "thermal_branches": [{"key": "outside->room", "conductance": 350.0}],
        "ventilation_branches": [],
        "aircon": [{
            "key": "AC", "set": "room", "outside": "outside",
            "pre_temp": 20.0, "mode": modes, "model": "DUCT_CENTRAL",
            "p_max": 440.0, "p1": 200.0, "q1": 0.3777777778, "q_max": 0.5222222222,
            "ac_spec": {
                "Q": {"heating": {"min": 2.706897, "mid": 3.866996, "rtd": 7.733992}},
                "P": {"heating": {"rtd": 2.056912}},
                "P_fan": {"heating": {"mid": 0.188981, "rtd": 0.241263}},
                "V_inner": {"heating": {"mid": 0.350587, "dsgn": 0.363011, "rtd": 0.459508}},
            },
        }],
    }


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("backend", ["klu", "eigen"])
def test_heating_load_increase_from_minimum_fan(heating_solver, monkeypatch, restart, backend):
    monkeypatch.setenv("VTSIMNX_THERMAL_DIRECT_LU", backend)
    raw = heating_fan_case(restart)
    built = build_config(raw, output_path=None, add_surface=False, add_aircon=True,
                         add_capacity=False, add_moisture_capacity=False)
    out = sr.run_solver(built)
    assert out["status"] == "ok", out
    art = sr.resolve_artifact_path(out["artifact_dir"])
    room = read_series(art, out, "thermal_temperature", "room")
    supply = read_series(art, out, "thermal_temperature", "AC")
    heat = read_series(art, out, "aircon_sensible_heat", "AC")
    assert room[-1] == pytest.approx(20.0, abs=1e-3), room
    assert 20.0 < supply[-1] < 60.0, supply
    assert heat[-1] == pytest.approx(7000.0, abs=2.0), heat
    if restart:
        assert heat[1] == pytest.approx(0.0, abs=1e-3), heat
        assert read_series(art, out, "vent_flow_rate", "room->AC")[1] == pytest.approx(0.0, abs=1e-10)
    else:
        assert_load_jump_physics(art, out, raw, room, supply, heat)
        assert_final_ptx_steps((art / "solver.log").read_text(), len(room))


def assert_load_jump_physics(art, out, raw, room, supply, heat):
    """The fan must really increase and the accepted coil/room heat must close."""
    flow = read_series(art, out, "vent_flow_rate", "room->AC")
    assert flow[-1] > flow[0] > 0
    outside = raw["nodes"][0]["t"]
    conductance = raw["thermal_branches"][0]["conductance"]
    for i, q in enumerate(heat):
        # These fixtures have no capacity or humidity term.
        assert q == pytest.approx(conductance * abs(room[i]-outside[i]), abs=.03)
        assert q == pytest.approx(1.2*1006.*flow[i]*abs(supply[i]-room[i]), abs=.03)
        assert 0 <= q <= 7733.992 + .001


def test_fan_retry_respects_coupling_limit(heating_solver):
    import re

    def run(coupling, control=None):
        raw = heating_fan_case()
        built = build_config(raw, output_path=None, add_surface=False,
                             add_aircon=True, add_capacity=False, add_moisture_capacity=False)
        built["simulation"]["iteration"] = {"max_coupling": coupling}
        if control is not None:
            built["simulation"]["iteration"]["max_aircon_control"] = control
        out = sr.run_solver(built)
        art = sr.resolve_artifact_path(out["artifact_dir"])
        log = (art / "solver.log").read_text()
        indices = list(map(int, re.findall(r"空気-熱-湿気 連成反復 (\d+):", log)))
        assert indices and max(indices) <= coupling
        return raw, out, art, log

    # The now separate outer controller can change its fan command without
    # using up the inner physical-solve budget. Success must still close.
    raw, out, art, log = run(2)
    assert out["status"] == "ok", out
    room = read_series(art, out, "thermal_temperature", "room")
    supply = read_series(art, out, "thermal_temperature", "AC")
    heat = read_series(art, out, "aircon_sensible_heat", "AC")
    assert room[-1] == pytest.approx(20.0, abs=1e-3)
    assert heat[-1] == pytest.approx(7000.0, abs=2.0)
    assert_load_jump_physics(art, out, raw, room, supply, heat)
    assert_final_ptx_steps(log, 2)

    # Do not remove the negative limit check: it belongs to the actual
    # owner of fan commands. A too-short outer budget cannot commit a step.
    _, out, _, log = run(2, 1)
    assert out["status"] == "error", out
    assert out["error_code"] == "aircon_max_iterations", out
    assert "タイムステップ終了" not in log


@pytest.mark.parametrize("backend", ["klu", "eigen"])
@pytest.mark.parametrize("return_conductance", [40.0, 200.0])
def test_minimum_fan_does_not_freeze_a_growing_distribution_load(heating_solver, monkeypatch, backend, return_conductance):
    # An intentionally uneven distribution exposes the minimum-flow latch:
    # lowering the fan increases supply temperature and the return-zone load.
    raw = heating_fan_case()
    raw["simulation"]["index"].update(end="2026-01-01T00:00:00", length=1)
    raw["nodes"] = [
        {"key": "outside", "t": 18.0},
        {"key": "room", "t": 20.0, "calc_t": True, "calc_p": True},
        {"key": "return", "t": 20.0, "calc_t": True, "p": 0.0},
        {"key": "supply", "t": 20.0, "calc_t": True, "calc_p": True},
    ]
    raw["thermal_branches"] = [
        {"key": "outside->room", "conductance": 150.0},
        {"key": "outside->return", "conductance": return_conductance},
    ]
    raw["ventilation_branches"] = [
        {"key": "supply->room", "alpha": 0.65, "area": 0.01},
        {"key": "room->return", "alpha": 0.65, "area": 2.0},
        {"key": "supply->return", "alpha": 0.65, "area": 0.25},
    ]
    raw["aircon"][0].update({"in": "return", "out": "supply", "mode": "HEATING"})
    monkeypatch.setenv("VTSIMNX_THERMAL_DIRECT_LU", backend)
    built = build_config(raw, output_path=None, add_surface=False, add_aircon=True,
                         add_capacity=False, add_moisture_capacity=False)
    out = sr.run_solver(built)
    art = sr.resolve_artifact_path(out["artifact_dir"])
    if return_conductance == 40.0:
        # The original distribution returns air above the COP model's 35 C
        # limit. Its thermal solution is valid, but electricity cannot be 0 W.
        assert out["status"] == "error", out
        assert out["error_code"] == "aircon_power_failed", out
        assert "適用温度範囲外" in out["error"] and "室内側温度=" in out["error"], out
        assert "最終状態整合" in (art / "solver.log").read_text()
        return
    assert out["status"] == "ok", out
    room = read_series(art, out, "thermal_temperature", "room")[0]
    return_temp = read_series(art, out, "thermal_temperature", "return")[0]
    supply = read_series(art, out, "thermal_temperature", "supply")[0]
    heat = read_series(art, out, "aircon_sensible_heat", "AC")[0]
    assert room == pytest.approx(20.0, abs=1e-3)
    assert 20.0 < supply < 100.0
    # Accepted coil heat must balance the two external conduction losses.
    assert heat == pytest.approx(150.0 * (room - 18.0) + return_conductance * (return_temp - 18.0), abs=0.1)
    assert heat > 2.0 * 773.3992  # It must not be replaced by the stale minimum.


def test_outdoor_below_power_model_range_stops_with_clear_error(heating_solver):
    # 電力モデルの適用温度範囲（外気 -20〜50 °C）外は、COP を外挿せずに止める（#125）。
    raw = heating_fan_case()
    raw["simulation"]["index"].update(end="2026-01-01T00:00:00", length=1)
    raw["nodes"][0]["t"] = [-25.0]
    raw["thermal_branches"][0]["conductance"] = 100.0
    raw["aircon"][0]["mode"] = "HEATING"
    built = build_config(raw, output_path=None, add_surface=False, add_aircon=True,
                         add_capacity=False, add_moisture_capacity=False)
    out = sr.run_solver(built)
    assert out["status"] == "error", out
    assert out["error_code"] == "aircon_power_failed", out
    assert "適用温度範囲外" in out["error"], out
    assert "mode=heating" in out["error"], out
    assert "in_node=room" in out["error"], out
    assert "outside_node=outside" in out["error"], out
    assert "外気温度=-25.000000°C（適用範囲 -20.000000〜50.000000°C）" in out["error"], out


def test_coupling_observation_does_not_change_series(heating_solver, monkeypatch):
    baseline = None
    for profile, trace in [("0", "0"), ("1", "0"), ("0", "1")]:
        monkeypatch.setenv("VTSIMNX_COUPLING_PROFILE", profile)
        monkeypatch.setenv("VTSIMNX_COUPLING_TRACE", trace)
        built = build_config(heating_fan_case(), output_path=None, add_surface=False,
                             add_aircon=True, add_capacity=False, add_moisture_capacity=False)
        out = sr.run_solver(built)
        assert out["status"] == "ok", out
        art = sr.resolve_artifact_path(out["artifact_dir"])
        series = {p.name: p.read_bytes() for p in art.glob("*.bin")}
        assert series
        groups = out["metrics"].get("coupling_profile")
        if baseline is None:
            baseline = series
            assert groups is None
            continue
        assert series == baseline
        assert groups["cause/first"]["calls"] >= 1
        # A full PTX solve holds the command fixed. The new physical solve
        # after an outer command must be observed, not an inner predictor.
        outer_causes = ("outer_airflow", "outer_numerical_retry")
        assert sum(groups.get("cause/" + cause, {}).get("calls", 0)
                   for cause in outer_causes) >= 1
        assert "cause/airflow" not in groups
        room = read_series(art, out, "thermal_temperature", "room")
        supply = read_series(art, out, "thermal_temperature", "AC")
        heat = read_series(art, out, "aircon_sensible_heat", "AC")
        assert_load_jump_physics(art, out, heating_fan_case(), room, supply, heat)
        assert_final_ptx_steps((art / "solver.log").read_text(), len(room))
        if trace == "0":
            assert "trace" not in groups
            continue
        report = groups["trace"]
        assert report["omitted"] == 0 and report["rows"]
        columns = report["columns"]
        assert all(len(row) == len(columns) for row in report["rows"])
        assert {row[columns.index("step_1based")] for row in report["rows"]} == {1, 2}
        assert any(row[columns.index("cause")] in outer_causes for row in report["rows"])
        for row in report["rows"]:
            if row[columns.index("inner")] == 1:
                assert not row[columns.index("comparable")]
