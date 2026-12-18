"""Closed, adiabatic air volume with a moisture-only buffer (#330, #386)."""
from datetime import datetime, timedelta

import numpy as np
import pytest

import app.solver_runner as sr
from app.builder import build_config
from .conftest import requires_solver
from .helpers import read_series


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("initial", [.008, .010, .012])
@pytest.mark.parametrize("moist", [False, True])
def test_closed_moisture_buffer(solver_workdir, dt, initial, moist):
    start = datetime(2026, 1, 1)
    mass, cap = 36., 18.
    raw = {
        "simulation": {
            "index": {"start": start.isoformat(), "length": 6, "timestep": dt,
                      "end": (start + timedelta(seconds=5*dt)).isoformat()},
            "tolerance": {"thermal": 1e-7, "convergence": 1e-7, "coupling_humidity": 1e-10},
            "calc_flag": {"p": False, "t": True, "x": True, "c": False},
            "coupling": {"moisture_enabled": True, "moist_enthalpy_enabled": moist},
        },
        "nodes": [{"key": "room", "t": 25., "x": .010, "v": 30., "calc_t": True,
                   "calc_x": True, "thermal_mass": mass*1006., "moisture_capacity": cap,
                   "moisture_capacity_unit": "kg/(kg/kg)"}],
    }
    cfg = build_config(raw, output_path=None, add_aircon=False, add_surface=False,
                       add_capacity=True, add_moisture_capacity=True)
    material, = [n for n in cfg["nodes"] if n.get("subtype") == "moisture"]
    material["x"] = initial
    out = sr.run_solver(cfg, run_id="buffer", write_manifest=False)
    assert out.get("status") == "ok", out.get("error")
    art = sr.resolve_artifact_path(out["artifact_dir"])
    t = np.r_[25., read_series(art, out, "thermal_temperature", "room")]
    x = np.r_[.010, read_series(art, out, "humidity_x", "room")]
    y = np.r_[initial, read_series(art, out, "humidity_x", material["key"])]
    assert t.size == x.size == y.size == 7

    # Independently solve the two backward Euler water balances at each step.
    # The builder sets G = cap/dt. Transfer is positive into the material.
    transfer = cap * (x[:-1] - y[:-1]) / (2. + cap/mass)
    np.testing.assert_allclose(mass * np.diff(x), -transfer, rtol=0, atol=6e-8)
    np.testing.assert_allclose(cap * np.diff(y), transfer, rtol=0, atol=4e-8)
    if not moist:
        np.testing.assert_allclose(t, 25., rtol=0, atol=1e-5)
        return

    h = 1006.*t + x*(2500800. + 1846.*t)
    # The moisture-only node stores no enthalpy. A second latent source
    # would change room enthalpy by roughly 2.5 MJ per kg transferred.
    np.testing.assert_allclose(h, h[0], rtol=0, atol=.01)
    # Exact product rule for x*T using endpoint means. Evaluate latent
    # energy from the independent water solution, not the reported room x.
    sensible = mass * (1006. + 923.*(x[1:] + x[:-1])) * np.diff(t)
    latent = (2500800. + 923.*(t[1:] + t[:-1])) * transfer
    np.testing.assert_allclose(sensible, latent, rtol=0, atol=.2)
