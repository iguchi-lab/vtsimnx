"""Independent four-port mass, water and thermal balance for HRV (#331)."""
import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]
CP, LV, CPV = 1006., 2500800., 1846.


def fan(q):
    return {"p_max": 100., "p1": 50., "q1": .9*q, "q_max": q}


def case(qex, *, heat=True, moisture=True, coupled=True, moist=False, summer=False, fixed=False):
    t, x, gain = (32., .014, -300.) if summer else (0., .002, 300.)
    return {
        "simulation": {
            "index": {"start": "2026-01-01 00:00:00", "end": "2026-01-02 23:00:00",
                      "timestep": 3600, "length": 48},
            "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7,
                          "coupling_humidity": 1e-10},
            "calc_flag": {"p": not fixed, "t": heat, "x": moisture, "c": False},
            "coupling": {"moisture_enabled": coupled, "moist_enthalpy_enabled": moist},
        },
        "nodes": [{"key": "OA", "t": t, "x": x, "p": 0.},
                  {"key": "R", "t": 20., "x": .008, "p": 0., "v": 30.,
                   "calc_t": heat, "calc_x": moisture, "calc_p": not fixed}],
        "ventilation_branches": (
            [] if fixed else [{"key": "R->OA", "type": "gap", "a": .01, "n": 1.5}]
        ) + [{"key": "void->R", "vol": 0., "humidity_generation": .1/3600}],
        "thermal_branches": [{"key": "OA->R", "conductance": 20.},
                             {"key": "void->R", "heat_generation": gain}],
        "heat_recovery_vent": [{"key": "H", "outdoor": "OA", "room": "R",
                               "recovery": "total", "eta_t": .8, "eta_x": .6,
                               **({"vol": .02} if fixed else
                                  {"supply": fan(.02), "exhaust": fan(qex)})}],
    }


def solve(raw, workdir):
    o, a = run_from_raw(raw_config=raw, run_id="hrv_balance", tmp_base_dir=workdir,
                        add_surface=False, add_capacity=False, add_moisture_capacity=False)
    def series(name, key):
        return np.array(read_series(a, o, name, key), dtype=float)[1:]
    return o, a, series


@pytest.mark.parametrize("qex", [.002, .01, .02, .04])
@pytest.mark.parametrize("newton", [False, True])
def test_hrv_pq_imbalance(qex, newton, solver_workdir, monkeypatch):
    if newton:
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "newton_hvac")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    o, a, s = solve(case(qex), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    room = s("thermal_temperature", "R")
    supply = s("thermal_temperature", "H")
    exhaust = s("thermal_temperature", "H_exhaust")
    xr = s("humidity_x", "R")
    xs = s("humidity_x", "H")
    xe = s("humidity_x", "H_exhaust")
    eff = np.minimum(ms, me)
    assert np.max(abs(ms*CP*supply - .8*eff*CP*room)) < .001
    assert np.max(abs(me*CP*(room-exhaust) - ms*CP*supply)) < .001
    assert np.max(abs(ms*(xs-.002) - .6*eff*(xr-.002))) < 1e-9
    assert np.max(abs(me*(xr-xe) - ms*(xs-.002))) < 1e-9
    assert s("hrv_sensible_heat", "H") == pytest.approx(ms*CP*supply, abs=.001)
    assert s("hrv_latent_heat", "H") == pytest.approx(ms*LV*(xs-.002), abs=.003)
    assert room == pytest.approx(300./(20. + CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)
    if newton:
        assert "[beta-coupling] newton_hvac accepted=1" in read_solver_log(a,o)


@pytest.mark.parametrize("coupled", [True, False])
@pytest.mark.parametrize("heat", [True, False])
@pytest.mark.parametrize("fixed", [True, False])
def test_hrv_moisture_feedback(coupled, heat, fixed, solver_workdir):
    _, _, s = solve(case(.02, heat=heat, coupled=coupled, fixed=fixed), solver_workdir)
    xr = s("humidity_x", "R")
    xs = s("humidity_x", "H")
    xe = s("humidity_x", "H_exhaust")
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    eff = np.minimum(ms, me)
    assert xs == pytest.approx(.002+.6*eff/ms*(xr-.002), abs=2e-9)
    assert xe == pytest.approx(xr-.6*eff/me*(xr-.002), abs=2e-9)
    assert xr[-1] == pytest.approx(.002+(.1/3600)/(max(ms[-1],me[-1])-.6*eff[-1]), abs=2e-8)
    if heat:
        assert s("thermal_temperature", "R") == pytest.approx(300./(20.+CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)

@pytest.mark.parametrize("fixed", [True, False])
def test_hrv_temperature_only(fixed, solver_workdir):
    _, _, s = solve(case(.01, moisture=False, fixed=fixed), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    eff = np.minimum(ms,me)
    assert s("thermal_temperature", "R") == pytest.approx(300./(20.+CP*(np.maximum(ms,me)-.8*eff)), abs=.0001)


@pytest.mark.parametrize("summer", [False, True])
def test_hrv_moist_enthalpy_four_port_balance(summer, solver_workdir):
    _, _, s = solve(case(.01, moist=True, summer=summer), solver_workdir)
    ms = s("vent_mass_flow_rate", "OA->H")
    me = s("vent_mass_flow_rate", "R->H_exhaust")
    def enthalpy(key):
        t = s("thermal_temperature", key)
        x = s("humidity_x", key)
        return CP*t+x*(LV+CPV*t)
    hs = ms*(enthalpy("H")-enthalpy("OA"))
    he = me*(enthalpy("R")-enthalpy("H_exhaust"))
    assert hs == pytest.approx(he, abs=.003)


@pytest.mark.parametrize("coupled, heat", [(True, True), (True, False), (False, False)])
def test_hrv_iteration_limit_diagnostics(coupled, heat, solver_workdir, monkeypatch):
    """Force a one-pass feedback failure, not the Tokyo house input."""
    from app.builder import build_config
    from app import solver_runner

    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "0")
    raw = case(.02, heat=heat, coupled=coupled, fixed=True)
    raw["simulation"]["iteration"] = {"max_coupling": 1}
    cfg = build_config(raw, output_path=None, add_surface=False,
                       add_capacity=False, add_moisture_capacity=False)
    result = solver_runner.run_solver(cfg, run_id="hrv-limit")
    assert result["status"] == "error", result
    message = str(result["error"])
    label = "recovery" if coupled else "humidity"
    assert f"HRV {label} boundaries did not converge" in message, message
    for field in ("tol_x_kg_kg=", "node=H ", "node=H_exhaust ", "dx_kg_kg=",
                  "dT_K=", "supply_kg_s=", "exhaust_kg_s="):
        assert field in message, message
    assert ("tol_T_K=" in message) == heat
