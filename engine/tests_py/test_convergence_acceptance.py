"""Physical acceptance regressions: conservation, capacity, retries and raw defects."""
import os
from pathlib import Path

import pytest

from app.builder import build_config
import app.solver_runner as sr
from tests_py.physics.helpers import read_series
from tests_py.test_heating_fan_coupling import heating_fan_case


@pytest.fixture(autouse=True)
def isolated_solver(tmp_path, monkeypatch):
    binary = Path(os.environ.get("VTSIMNX_TEST_SOLVER", str(sr.SOLVER_EXE))).resolve()
    if not binary.is_file():
        pytest.skip("solver binary not found")
    monkeypatch.setattr(sr, "SOLVER_EXE", binary)
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)


def build(raw, aircon=True):
    return build_config(raw, output_path=None, add_surface=False, add_aircon=aircon,
                        add_capacity=False, add_moisture_capacity=False)


def result(built):
    out = sr.run_solver(built)
    assert out["status"] == "ok", out
    art = sr.resolve_artifact_path(out["artifact_dir"])
    log = (art / "solver.log").read_text()
    assert "最終状態整合" in log
    return out, art


def fixed_flow(ac, flow=0.363011):
    for key in ("p_max", "p1", "q1", "q_max"):
        ac.pop(key, None)
    ac["vol"] = flow


@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("mode", ["HEATING", "AUTO", "OFF"])
@pytest.mark.parametrize("generation", [0.0, 1e-6, 1e-5])
def test_closed_room_preserves_generated_water(coupled, mode, generation):
    raw = heating_fan_case()
    raw["simulation"]["index"].update(end="2026-01-01T00:00:00", length=1)
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = {"moisture_enabled": coupled}
    raw["simulation"]["tolerance"]["coupling_humidity"] = 1e-8
    raw["nodes"][0].update(t=19.0, x=0.01)
    raw["nodes"][1].update(x=0.01, calc_x=True, v=30.0)
    raw["aircon"][0]["mode"] = mode
    if mode == "AUTO":
        # AUTO can select either compressor mode; provide both model specs.
        for group in raw["aircon"][0]["ac_spec"].values():
            if isinstance(group, dict) and "heating" in group:
                group["cooling"] = dict(group["heating"])
    fixed_flow(raw["aircon"][0], 0.0363011)
    raw["humidity_source"] = [{"key": "generation", "room": "room",
                               "generation_rate": generation}]
    out, art = result(build(raw))
    x = read_series(art, out, "humidity_x", "room")[0]
    # Closed 36 kg dry-air inventory: recirculation cannot remove any water.
    assert x == pytest.approx(0.01 + generation * 3600 / (1.2 * 30), abs=1e-8)
    if mode in ("HEATING", "AUTO"):
        supply_x = read_series(art, out, "humidity_x", "AC")[0]
        assert supply_x == pytest.approx(x, abs=1e-8)


@pytest.mark.parametrize("method", ["rh95", "bf", "coil_aoaf", "ideal_rh60"])
@pytest.mark.parametrize("coupled", [False, True])
@pytest.mark.parametrize("humidity_tolerance", [None, 1e-8])
def test_inactive_cooling_model_conserves_water(method, coupled, humidity_tolerance):
    raw = heating_fan_case()
    raw["simulation"]["index"].update(end="2026-01-01T00:00:00", length=1)
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = {"moisture_enabled": coupled}
    if humidity_tolerance is not None:
        raw["simulation"]["tolerance"]["coupling_humidity"] = humidity_tolerance
    raw["nodes"][0].update(t=21.0, x=0.005)
    raw["nodes"][1].update(x=0.005, calc_x=True, v=30.0)
    ac = raw["aircon"][0]
    ac["mode"] = "COOLING"
    for group in ac["ac_spec"].values():
        if isinstance(group, dict) and "heating" in group:
            group["cooling"] = group.pop("heating")
    ac["ac_spec"]["latent_method"] = "none" if method == "ideal_rh60" else method
    if method == "ideal_rh60":
        ac["pre_rh"] = 60.0
    fixed_flow(ac, 0.0363011)
    raw["humidity_source"] = [{"key": "generation", "room": "room", "generation_rate": 1e-6}]
    out, art = result(build(raw))
    x = read_series(art, out, "humidity_x", "room")[0]
    latent = read_series(art, out, "aircon_latent_heat", "AC")[0]
    assert latent == pytest.approx(0.0, abs=1e-6)
    # A loose iterate tolerance cannot turn a dry coil into a water sink.
    assert x == pytest.approx(0.0051, abs=1e-8)
    assert read_series(art, out, "humidity_x", "AC")[0] == pytest.approx(x, abs=1e-8)


@pytest.mark.parametrize("moist_enthalpy", [False, True])
@pytest.mark.parametrize("relaxation", [0.5, 1e-6])
def test_final_water_balance_checks_the_relaxed_state(relaxation, moist_enthalpy):
    raw = heating_fan_case()
    raw["simulation"]["index"].update(end="2026-01-01T00:00:00", length=1)
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = {"moisture_enabled": True, "humidity_relaxation": relaxation,
                                      "moist_enthalpy_enabled": moist_enthalpy}
    raw["nodes"][0].update(t=19.0, x=0.01)
    raw["nodes"][1].update(x=0.01, calc_x=True, v=30.0)
    raw["aircon"][0]["mode"] = "HEATING"
    fixed_flow(raw["aircon"][0], 0.0363011)
    raw["humidity_source"] = [{"key": "generation", "room": "room", "generation_rate": 1e-6}]
    if relaxation < 1e-5:
        raw["simulation"]["iteration"] = {"max_coupling": 30, "max_aircon_control": 30}
        out = sr.run_solver(build(raw))
        assert out["status"] == "error", out
        assert out["error_code"] == "coupling_max_iterations", out
        # Either coupling or final-state acceptance may reject first; neither
        # may export this under-relaxed, non-conservative state as successful.
    else:
        out, art = result(build(raw))
        assert read_series(art, out, "humidity_x", "room")[0] == pytest.approx(0.0101, abs=1e-8)
        log = (art / "solver.log").read_text()
        if moist_enthalpy:
            assert "[beta-coupling] newton_moist_coupled accepted=1" in log
        else:
            assert "最終水分収支未達" in log


@pytest.mark.parametrize("mode", ["HEATING", "COOLING"])
@pytest.mark.parametrize("fixed", [False, True])
@pytest.mark.parametrize("restart", [False, True])
def test_load_jump_updates_all_airflow_paths(mode, fixed, restart):
    raw = heating_fan_case(restart)
    ac = raw["aircon"][0]
    target = 20.0
    if mode == "COOLING":
        target = 26.0
        raw["nodes"][0]["t"] = [27.0, 25.0, 46.0] if restart else [27.0, 46.0]
        raw["nodes"][1]["t"] = target
        ac["pre_temp"] = target
        ac["mode"] = ["COOLING", "OFF", "COOLING"] if restart else ["COOLING"] * 2
        for group in ac["ac_spec"].values():
            if isinstance(group, dict) and "heating" in group:
                group["cooling"] = group.pop("heating")
        ac["ac_spec"]["latent_method"] = "none"
    if fixed:
        fixed_flow(ac)
        raw["simulation"]["calc_flag"]["p"] = False
    out, art = result(build(raw))
    room = read_series(art, out, "thermal_temperature", "room")
    supply = read_series(art, out, "thermal_temperature", "AC")
    heat = read_series(art, out, "aircon_sensible_heat", "AC")
    assert room[-1] == pytest.approx(target, abs=1e-3)
    assert -10 < supply[-1] < 60
    assert abs(heat[-1]) == pytest.approx(7000.0, abs=2.0)
    flow = read_series(art, out, "vent_flow_rate", "room->AC")
    assert flow[-1] > flow[0] > 0.0
    if restart:
        assert heat[1] == pytest.approx(0.0, abs=1e-3)
        assert flow[1] == pytest.approx(0.0, abs=1e-10)
    else:
        # Check the resolved airflow, whether the joint Newton row or
        # the prescribed-command outer update owns the fan change.
        log = (art / "solver.log").read_text()
        assert "空調風量先行補正" in log or any(
            "accepted=1 duct=1" in line for line in log.splitlines())


def test_remote_room_setpoint_cannot_bypass_capacity_limit():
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
        {"key": "outside->return", "conductance": 40.0},
    ]
    raw["ventilation_branches"] = [
        {"key": "supply->room", "alpha": 0.65, "area": 0.01},
        {"key": "room->return", "alpha": 0.65, "area": 2.0},
        {"key": "supply->return", "alpha": 0.65, "area": 0.25},
    ]
    ac = raw["aircon"][0]
    ac.update({"in": "return", "out": "supply", "mode": "HEATING"})
    ac["ac_spec"]["Q"]["heating"] = {"min": 0.01, "mid": 0.05, "rtd": 0.1, "max": 0.1}
    out, art = result(build(raw))
    heat = read_series(art, out, "aircon_sensible_heat", "AC")[0]
    room = read_series(art, out, "thermal_temperature", "room")[0]
    return_t = read_series(art, out, "thermal_temperature", "return")[0]
    assert 0.0 < heat <= 100.1
    assert room < 20.0  # The unmet load must not be hidden by exceeding Q.max.
    assert heat == pytest.approx(150 * (room - 18) + 40 * (return_t - 18), abs=0.02)


def phase_change_case(alpha, *, dt=3600, initial=.002, reverse=False, ventilated=False):
    raw = {
        "simulation": {
            "index": {"start": "2026-01-01T00:00:00", "end": "2026-01-01T00:00:00",
                      "length": 1, "timestep": dt},
            "calc_flag": {"p": False, "t": True, "x": True, "c": False},
            "tolerance": {"thermal": 1e-3, "convergence": 1e-3, "coupling_humidity": 1e-8},
            "coupling": {"moisture_enabled": True, "latent_coupling_mode": "from_phase_change",
                         "latent_relaxation": alpha, "latent_absolute_tolerance_w": 1e-3,
                         "latent_relative_tolerance": 1e-3},
            "log": {"verbosity": 1},
        },
        "nodes": [{"key": "outside", "t": 20.0, "x": 0.01},
                  {"key": "room", "t": 20.0, "calc_t": True, "x": 0.01, "calc_x": True, "v": 100.0},
                  {"key": "mat", "t": 20.0, "calc_t": True, "x": initial, "calc_x": True}],
        "thermal_branches": [{"key": "outside->room", "conductance": 10.0},
                             {"key": "outside->mat", "conductance": 10.0},
                             {"key": "room->mat" if reverse else "mat->room", "conductance": 0.0, "moisture_conductance": 0.002}],
        "ventilation_branches": [],
    }
    if ventilated:
        sim = raw["simulation"]
        sim["calc_flag"]["p"] = True
        sim["ventilation_balance"] = "mass"
        sim["tolerance"].update(ventilation=1e-9, thermal=1e-7, convergence=1e-7,
                                coupling_humidity=1e-10)
        sim["coupling"].update(moist_enthalpy_enabled=True,
                               latent_absolute_tolerance_w=1e-7, latent_relative_tolerance=1e-9)
        raw["nodes"][0].update(p=8., x=.007)
        raw["nodes"][1].update(p=2., calc_p=True)
        raw["nodes"].append(dict(key="sink", p=0., t=20., x=.007))
        raw["ventilation_branches"] = [
            dict(key=key, type="simple_opening", alpha=.7, area=.01)
            for key in ("outside->room", "room->sink")]
    built = build(raw, aircon=False)
    next(n for n in built["nodes"] if n["key"] == "mat")["moisture_capacity"] = 50.0
    return built


@pytest.mark.parametrize("alpha", [1.0, 0.5])
def test_phase_change_heat_is_balanced_before_acceptance(alpha):
    out, art = result(phase_change_case(alpha))
    mat_t = read_series(art, out, "thermal_temperature", "mat")[0]
    # Independent implicit two-inventory exchange, L=2.5 MJ/kg.
    final_x_difference = 0.008 / (1 + 3600 * 0.002 * (1 / 50 + 1 / 120))
    latent_w = 2_500_000 * 0.002 * final_x_difference
    assert 10 * (mat_t - 20) == pytest.approx(latent_w, abs=0.04)
    # Sensible energy does not include donor-vapour enthalpy in the room.
    assert read_series(art, out, "thermal_temperature", "room")[0] == pytest.approx(20., abs=1e-3)


@pytest.mark.parametrize("alpha", [1., .5])
@pytest.mark.parametrize("initial", [.002, .012])
@pytest.mark.parametrize("dt,reverse", [(60, True), (3600, False)])
def test_moist_material_exchange_closes_both_energy_rows(alpha, initial, dt, reverse):
    built = phase_change_case(alpha, dt=dt, initial=initial, reverse=reverse)
    sim = built["simulation"]
    sim["coupling"].update(moist_enthalpy_enabled=True, latent_absolute_tolerance_w=1e-6,
                            latent_relative_tolerance=1e-8)
    out, art = result(built)

    def sample(field, node):
        return read_series(art, out, field, node)[0]

    ta, tm = [sample("thermal_temperature", key) for key in ("room", "mat")]
    xa, xm = [sample("humidity_x", key) for key in ("room", "mat")]
    # Recover both inventories analytically before multiplying by L/dt.
    # Subtracting serialized float32 values would lose precision at 60 s.
    transfer = .002 * (.01 - initial) / (1 + dt * .002 * (1 / 50 + 1 / 120))
    air_x = .01 - dt * transfer / 120
    assert xa == pytest.approx(air_x, abs=1e-9)
    assert xm == pytest.approx(initial + dt * transfer / 50, abs=1e-9)
    assert .002 * (xa - xm) == pytest.approx(transfer, abs=1e-10)

    def vapor(t):
        return 2500800. + 1846. * t

    phase = transfer * vapor(ta if transfer > 0 else tm)
    storage = 120 / dt * (air_x * vapor(ta) - .01 * vapor(20.))
    air = 10 * (ta - 20) + storage
    material = 10 * (tm - 20)
    assert air + phase == pytest.approx(0, abs=.001)
    assert material - phase == pytest.approx(0, abs=.001)
    assert air + material == pytest.approx(0, abs=.001)


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("initial", [.002, .012])
@pytest.mark.parametrize("density", ["dry", "moist"])
def test_ventilated_material_reduced_ptx(monkeypatch, dt, initial, density):
    from copy import deepcopy
    from tests_py.physics.helpers import read_solver_log

    case = phase_change_case(1., dt=dt, initial=initial, ventilated=True)
    if density == "moist":
        case["simulation"].update(ventilation_density="moist", ventilation_opening_density="upwind")

    def run():
        out, art = result(deepcopy(case))
        def first(field, node):
            return float(read_series(art, out, field, node)[0])
        return [first("thermal_temperature", v) for v in ("room", "mat")] + [
            first("humidity_x", v) for v in ("room", "mat")] + [
            first("vent_mass_flow_rate", key) for key in ("outside->room", "room->sink")
        ] + [first("vent_pressure", "room")], read_solver_log(art, out)

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "newton_moist_coupled")
    ref, _ = run()
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    trial, log = run()
    assert "newton_moist_coupled accepted=1" in log, log[-4000:]
    assert "xEliminated=2 " in log
    for a, b, tol in zip(trial, ref, [2e-5, 2e-5, 1e-8, 1e-8, 1e-8, 1e-8, 1e-5]):
        assert abs(a-b) <= tol
    ta, tm, xa, xm, mi, mo, _ = trial
    assert mi > 0 and abs(mi-mo) < 1e-8
    g = .002 * (xa-xm)
    assert g * (.01-initial) > 0
    assert abs(120/dt*(xa-.01)+mo*xa-mi*.007+g) < 2e-9
    assert abs(50/dt*(xm-initial)-g) < 1e-9

    def h(t, x):
        return 1006*t + x*(2500800+1846*t)

    transfer = g*(2500800+1846*(ta if g > 0 else tm))
    storage = 120/dt*(xa*(2500800+1846*ta)-.01*(2500800+1846*20))
    air = 10*(ta-20)+storage+mi*(h(ta,xa)-h(20,.007))
    mat = 10*(tm-20)
    assert abs(air+transfer) < .005
    assert abs(mat-transfer) < .001
    assert abs(air+mat) < .005


def test_moist_phase_change_refuses_missing_material_heat_row():
    built = phase_change_case(1.)
    built["simulation"]["coupling"]["moist_enthalpy_enabled"] = True
    next(n for n in built["nodes"] if n["key"] == "mat")["calc_t"] = False
    out = sr.run_solver(built)
    assert out["status"] == "error", out
    assert "phase_change requires coupled air and material nodes" in str(out)


def test_tiny_relaxation_is_not_false_convergence():
    built = phase_change_case(1e-6)
    built["simulation"]["iteration"] = {"max_coupling": 30}
    out = sr.run_solver(built)
    assert out["status"] == "error", out
    assert out["error_code"] == "coupling_max_iterations", out
