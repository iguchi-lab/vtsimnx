"""Transport basis, source and flux invariants for temperature-dependent ventilation (#332)."""
import json
import math

import pytest

from .conftest import requires_solver
from .helpers import read_series, read_solver_log, run_from_raw

pytestmark = [pytest.mark.physics, requires_solver]

RHO0 = 1.2
P, R = 101325.0, 287.055


def config(length=48, basis=None, balance="mass"):
    sim = {"index": {"start": "2026-01-01T00:00:00", "end": "2026-01-02T23:00:00",
                     "length": length, "timestep": 3600},
           "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7},
           "ventilation_balance": balance}
    if basis is not None:
        sim["concentration_basis"] = basis
    return {"simulation": sim, "nodes": [], "ventilation_branches": [], "thermal_branches": []}


def solve(raw, workdir):
    o, a = run_from_raw(raw_config=raw, run_id="concentration_basis", tmp_base_dir=workdir,
                        add_surface=False, add_capacity=False)
    return o, a, lambda name, key: read_series(a, o, name, key)


@pytest.mark.parametrize("outdoor", [20., 0., -10., 35.])
@pytest.mark.parametrize("balance", ["mass", "volume"])
@pytest.mark.parametrize("basis", ["per_volume", "mixing_ratio"])
def test_uniform_concentration_stack(outdoor, balance, basis, solver_workdir):
    raw = config(basis=basis, balance=balance)
    raw["nodes"] = [{"key": "OA", "t": outdoor, "p": 0., "c": 1000.},
                    {"key": "R", "t": 20., "calc_p": True, "calc_c": True, "c": 1000., "v": 30.}]
    raw["ventilation_branches"] = [
        {"key": "OA->R", "type": "simple_opening", "alpha": .6, "area": .01,
         "h_from": 0., "h_to": 0.},
        {"key": "R->OA", "type": "simple_opening", "alpha": .6, "area": .01,
         "h_from": 5., "h_to": 5.}]
    _, _, s = solve(raw, solver_workdir)
    c = s("concentration_c", "R")
    expected = 1000. * ((outdoor + 273.15) / 293.15 if basis == "per_volume" and balance == "mass" else 1.)
    assert c[-1] == pytest.approx(expected, abs=.002)
    if basis == "mixing_ratio" or balance == "volume":
        assert c == pytest.approx([1000.] * len(c), abs=.002)
    for edge, src, dst in [("OA->R", 1000., c[-1]), ("R->OA", c[-1], 1000.)]:
        q = (s("vent_mass_flow_rate", edge)[-1] / RHO0
             if basis == "mixing_ratio" and balance == "mass"
             else s("vent_flow_rate", edge)[-1])
        assert s("concentration_flux", edge)[-1] == pytest.approx(q * (src if q >= 0 else dst), abs=1e-5)


@pytest.mark.parametrize("basis", [None, "per_volume", "mixing_ratio"])
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("moist", [False, True])
def test_fixed_flow_source_filter_and_flux(basis, reverse, moist, solver_workdir):
    raw = config(length=1, basis=basis)
    raw["nodes"] = [{"key": "OA", "t": 0., "c": 400.},
                    {"key": "R", "t": 20., "c": 1000., "calc_c": True, "v": 30.}]
    if moist:
        raw["simulation"]["ventilation_density"] = "moist"
        raw["nodes"][0]["x"] = .003
        raw["nodes"][1]["x"] = .012
    e1, e2 = ("R->OA", "OA->R") if reverse else ("OA->R", "R->OA")
    q0, eta, gen = .02, .25, 5.
    sign = -1. if reverse else 1.
    raw["ventilation_branches"] = [{"key": e1, "vol": sign*q0, "eta": eta},
                                   {"key": e2, "vol": sign*q0},
                                   {"key": "void->R", "vol": 0., "dust_generation": gen},
                                   {"key": "void->R", "vol": 0., "dust_generation": 999., "enable": False}]
    o, a, s = solve(raw, solver_workdir)
    rho_in = P/(R*273.15) / (1.+.003/.622 if moist else 1.)
    rho_out = P/(R*293.15) / (1.+.012/.622 if moist else 1.)
    qin = q0 if basis == "mixing_ratio" else q0*RHO0/rho_in
    qout = q0 if basis == "mixing_ratio" else q0*RHO0/rho_out
    ceq = (gen + qin*(1-eta)*400.)/qout
    expected = ceq + (1000.-ceq)*math.exp(-qout*3600/30.)
    c = s("concentration_c", "R")[-1]
    assert c == pytest.approx(expected, abs=.0002)
    assert s("concentration_flux", e1)[-1] == pytest.approx(sign*qin*(1-eta)*400., abs=1e-5)
    assert s("concentration_flux", e2)[-1] == pytest.approx(sign*qout*c, abs=1e-5)
    schema = json.loads((a / "schema.json").read_text())
    assert schema["concentration_basis"] == (basis or "per_volume")
    assert schema["concentration_flux_basis"] == ("reference_dry_air_volume" if basis == "mixing_ratio" else "actual_volume")
    if basis is None:
        assert "concentration_basis omitted" in read_solver_log(a, o)


@pytest.mark.parametrize("basis", ["per_volume", "mixing_ratio"])
def test_hrv_junction_preserves_transport_with_different_temperature(basis, solver_workdir):
    raw = config(length=48, basis=basis)
    raw["nodes"] = [{"key": "OA", "t": 0., "c": 1000.},
                    {"key": "R", "t": 20., "c": 1000., "calc_c": True, "v": 30.}]
    raw["heat_recovery_vent"] = [{"key": "H", "outdoor": "OA", "room": "R", "vol": .02}]
    _, _, s = solve(raw, solver_workdir)
    expected = 1000. if basis == "mixing_ratio" else 1000.*273.15/293.15
    assert s("concentration_c", "R")[-1] == pytest.approx(expected, abs=.002)
    for p, q in (("OA->H", "H->R"), ("R->H_exhaust", "H_exhaust->OA")):
        assert s("concentration_flux", p)[-1] == pytest.approx(s("concentration_flux", q)[-1], abs=1e-5)
