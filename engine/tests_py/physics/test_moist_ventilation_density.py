"""Pressure density and dry-air transport must not be interchangeable (#333)."""
import math

import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]


def rho(t, x, moist):
    da = 101325. / (287.055 * (t + 273.15))
    if moist:
        da /= 1. + x / .622
    return da, da * (1. + x) if moist else da


def stack(ti, xi, to, xo, mode, humidity=False):
    return {
        "simulation": {
            "index": {"start": "2026-01-01T00:00:00", "end": "2026-01-01T03:00:00",
                      "length": 4, "timestep": 3600},
            "ventilation_density": mode,
            "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7},
        },
        "nodes": [{"key": "OA", "t": to, "x": xo, "p": 0.},
                  {"key": "R", "t": ti, "x": xi, "v": 30., "calc_p": True, "calc_x": humidity}],
        "ventilation_branches": [
            {"key": "OA->R", "type": "simple_opening", "alpha": .6, "area": .01,
             "h_from": 0., "h_to": 0.},
            {"key": "R->OA", "type": "simple_opening", "alpha": .6, "area": .01,
             "h_from": 5., "h_to": 5.}],
        "thermal_branches": [],
    }


def expected(ti, xi, to, xo, moist):
    di, ri = rho(ti, xi, moist)
    do, ro = rho(to, xo, moist)
    delta = ro - ri
    # Pressure drops sum to g H |rho_m,o - rho_m,i|; dry mass passes both openings.
    return math.copysign(.006 * math.sqrt(2 * 9.80665 * 5. * abs(delta) /
                                         (ro / do**2 + ri / di**2)), delta)


@pytest.mark.parametrize("ti,xi,to,xo", [(20., .006, 0., .003), (26., .011, 30., .018),
                                          (27., .012, 27., .020)])
@pytest.mark.parametrize("mode", ["dry", "moist"])
def test_stack(ti, xi, to, xo, mode, solver_workdir):
    raw = stack(ti, xi, to, xo, mode)
    o, a = run_from_raw(raw_config=raw, run_id="density_stack", tmp_base_dir=solver_workdir,
                        add_surface=False, add_capacity=False)
    m = expected(ti, xi, to, xo, mode == "moist")
    for edge in ["OA->R", "R->OA"]:
        assert read_series(a, o, "vent_mass_flow_rate", edge) == pytest.approx([m] * 4, abs=1e-8)
    q = read_series(a, o, "vent_flow_rate", "OA->R")[-1]
    upstream = (to, xo) if m >= 0 else (ti, xi)
    assert m == pytest.approx(q * rho(*upstream, mode == "moist")[0], abs=1e-8)


def test_moist_humidity_feeds_pressure(solver_workdir):
    ti, xi, to, xo = 26., .011, 30., .018
    raw = stack(ti, xi, to, xo, "moist", humidity=True)
    o, a = run_from_raw(raw_config=raw, run_id="density_feedback", tmp_base_dir=solver_workdir,
                        add_surface=False, add_capacity=False)
    x = read_series(a, o, "humidity_x", "R")
    m = read_series(a, o, "vent_mass_flow_rate", "OA->R")
    q = read_series(a, o, "vent_flow_rate", "OA->R")
    assert abs(x[-1] - xi) > .001
    for j in range(len(x)):
        assert m[j] == pytest.approx(expected(ti, x[j], to, xo, True), abs=1e-8)
        assert m[j] == pytest.approx(q[j] * rho(ti, x[j], True)[0], abs=1e-8)


@pytest.mark.parametrize("newton", [False, True])
def test_moist_thermal_buoyancy_with_fixed_humidity(newton, monkeypatch, solver_workdir):
    if newton:
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "newton_direct")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    ti, xi, to, xo = 20., .006, 0., .003
    raw = stack(ti, xi, to, xo, "moist")
    raw["nodes"][1].update(calc_t=True, thermal_mass=240000.)
    raw["thermal_branches"] = [
        {"key": "OA->R", "conductance": 15.},
        {"key": "void->R", "heat_generation": 500.}]
    o, a = run_from_raw(raw_config=raw, run_id="density_thermal", tmp_base_dir=solver_workdir,
                        add_surface=False, add_capacity=False)
    t = read_series(a, o, "thermal_temperature", "R")
    m = read_series(a, o, "vent_mass_flow_rate", "OA->R")
    for j in range(len(t)):
        assert m[j] == pytest.approx(expected(t[j], xi, to, xo, True), abs=1e-8)


@pytest.mark.parametrize("xi,xo", [(.012, .020), (.020, .012)])
@pytest.mark.parametrize("basis", ["per_volume", "mixing_ratio"])
def test_humidity_buoyancy_preserves_concentration_basis(xi, xo, basis, solver_workdir):
    # With no temperature difference, moist buoyancy alone induces either flow direction.
    ti = to = 27.
    raw = stack(ti, xi, to, xo, "moist")
    raw["simulation"]["concentration_basis"] = basis
    raw["nodes"][0]["c"] = 1000.
    raw["nodes"][1].update(c=1000., calc_c=True)
    o, a = run_from_raw(raw_config=raw, run_id="density_concentration", tmp_base_dir=solver_workdir,
                        add_surface=False, add_capacity=False)
    m = expected(ti, xi, to, xo, True)
    assert abs(m) > .001
    di, _ = rho(ti, xi, True)
    do, _ = rho(to, xo, True)
    if basis == "mixing_ratio":
        qin = qout = abs(m)/1.2
    else:
        qin, qout = abs(m)/do, abs(m)/di
    ceq = 1000.*qin/qout
    c = read_series(a, o, "concentration_c", "R")
    reference = [ceq+(1000.-ceq)*math.exp(-qout*3600.*(j+1)/30.) for j in range(4)]
    assert c == pytest.approx(reference, abs=.002)
    for edge in ("OA->R", "R->OA"):
        assert read_series(a, o, "vent_mass_flow_rate", edge) == pytest.approx([m]*4, abs=1e-8)
    inflow, outflow = ("OA->R", "R->OA") if m > 0. else ("R->OA", "OA->R")
    sign = math.copysign(1., m)
    assert read_series(a, o, "concentration_flux", inflow)[-1] == pytest.approx(sign*qin*1000., abs=1e-5)
    assert read_series(a, o, "concentration_flux", outflow)[-1] == pytest.approx(sign*qout*c[-1], abs=1e-5)
