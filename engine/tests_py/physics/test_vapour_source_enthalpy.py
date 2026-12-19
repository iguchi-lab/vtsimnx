"""Independent water and enthalpy ledgers (#330), including zero and reversed flow."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("source_type", ["no_source", None, "vapor_injection", "external_source", "room_evaporation"])
@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("flow", [0.02, 0.0, -0.02])
@pytest.mark.parametrize("dry_storage", [True, False], ids=["full", "vapour_only"])
def test_vapour_source_energy(solver_workdir, source_type, flow, dt, dry_storage):
    # A scheduled source on the declared target, even when the branch reverses.
    g = np.array([0., 0.1, 0.1, 0., 0.2, 0.]) / 3600.
    enabled = [True, True, False, True, True, True]
    source = {"key": "outside->room", "vol": flow, "humidity_generation": g.tolist(),
              "enable": enabled}
    if source_type == "no_source":
        del source["humidity_generation"]
        g.fill(0.)
    elif source_type is not None:
        source["humidity_source_type"] = source_type
    # Independent, constant balanced ventilation; the generation branch is
    # counterbalanced by its partner when enabled, so total exchange is fixed.
    boundary_x = np.array([.010, .011, .006, .005, .009, .008]) if source_type == "no_source" else np.full(6, .008)
    start = datetime(2026, 1, 1)
    raw = {
        "simulation": {
            "index": {"start": start.isoformat(),
                      "end": (start + timedelta(seconds=5*dt)).isoformat(),
                      "timestep": dt, "length": 6},
            "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7,
                          "coupling_humidity": 1e-10},
            "calc_flag": {"p": False, "t": True, "x": True, "c": False},
            "coupling": {"moisture_enabled": True, "moist_enthalpy_enabled": True},
        },
        "nodes": [{"key": "outside", "t": 25., "x": boundary_x.tolist()},
                  {"key": "room", "t": 25., "x": .008, "calc_t": True, "calc_x": True, "v": 30., "thermal_mass": 1.2 * 1006. * 30.},
                  {"key": "boundary", "t": 25., "x": boundary_x.tolist()}],
        "ventilation_branches": [
            source, {"key": "room->outside", "vol": flow, "enable": enabled},
            {"key": "boundary->room", "vol": .02}, {"key": "room->boundary", "vol": .02},
        ],
        "thermal_branches": [{"key": "outside->room", "conductance": 5.}],
    }
    out, art = run_from_raw(raw_config=raw, run_id="vapour_source", tmp_base_dir=solver_workdir,
                            add_surface=False, add_capacity=dry_storage, add_moisture_capacity=False)
    t = np.array(read_series(art, out, "thermal_temperature", "room"), dtype=float)
    x = np.array(read_series(art, out, "humidity_x", "room"), dtype=float)
    assert t.shape == x.shape == g.shape

    def h(t, x):
        return 1006. * t + x * (2500800. + 1846. * t)

    h_room = h(t, x)
    m = 1.2 * (.02 + abs(flow) * np.array(enabled))
    g *= enabled
    water = 1.2 * 30. / dt * (x - np.r_[.008, x[:-1]]) - m * (boundary_x - x) - g
    injection = 0. if source_type == "room_evaporation" else g * (2500800. + 1846. * t)
    # Storage excludes dry air when there is no capacity branch. Airflow
    # always transports the full enthalpy, even in that case.
    stored = h_room if dry_storage else h_room - 1006.*t
    initial = h(25., .008) if dry_storage else h(25., .008) - 1006.*25.
    energy = (1.2 * 30. / dt * (stored - np.r_[initial, stored[:-1]])
              - m * (h(25., boundary_x) - h_room) - 5. * (25. - t) - injection)
    # Float32 output: two readings within [0, 32) C, [0, 0.016) kg/kg.
    # Bound the propagated rounding of storage and advection independently.
    eps_t, eps_x = 2.**-20, 2.**-31
    assert np.all((0. <= t) & (t < 32.)) and np.all((0. <= x) & (x < .015625))
    scale = 2.*36./dt + m if dt < 3600 else 0.
    assert np.all(abs(water) < 2e-10 + scale*eps_x)
    assert np.all(abs(energy) < 2e-3 + scale*(1040.*eps_t + 2.57e6*eps_x))
    if source_type == "no_source":
        assert np.ptp(x) > 1e-5
    if source_type == "room_evaporation":
        assert min(t) < 25.
        if dt == 3600:
            assert min(t) < 24.
    else:
        assert np.max(abs(t - 25.)) < 1e-4


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("flow", [0., .02])
def test_closed_rooms_conserve_enthalpy_and_water(solver_workdir, dt, flow):
    """Two insulated air volumes, isolated or exchanging equal dry-air mass."""
    start = datetime(2026, 1, 1)
    initial = [("A", 30., 28., .012), ("B", 50., 18., .006)]
    raw = {
        "simulation": {
            "index": {"start": start.isoformat(),
                      "end": (start + timedelta(seconds=5*dt)).isoformat(),
                      "timestep": dt, "length": 6},
            "tolerance": {"thermal": 1e-7, "convergence": 1e-7, "coupling_humidity": 1e-10},
            "calc_flag": {"p": False, "t": True, "x": True, "c": False},
            "coupling": {"moisture_enabled": True, "moist_enthalpy_enabled": True},
        },
        "nodes": [{"key": k, "t": t, "x": x, "calc_t": True, "calc_x": True,
                   "v": v, "thermal_mass": 1.2*1006.*v} for k, v, t, x in initial],
        "ventilation_branches": [{"key": "A->B", "vol": flow}, {"key": "B->A", "vol": flow}],
    }
    out, art = run_from_raw(raw_config=raw, run_id="closed_pair", tmp_base_dir=solver_workdir,
                            add_surface=False, add_moisture_capacity=False)
    # Backward Euler applied independently to water and total enthalpy.
    for field in ("x", "h"):
        values = []
        for k, v, t0, x0 in initial:
            t = np.array(read_series(art, out, "thermal_temperature", k), dtype=float)
            x = np.array(read_series(art, out, "humidity_x", k), dtype=float)
            t, x = np.r_[t0, t], np.r_[x0, x]
            values.append(x if field == "x" else 1006.*t + x*(2500800. + 1846.*t))
        for i, (_, v, _, _) in enumerate(initial):
            exchange = 1.2*flow*(values[1-i][1:] - values[i][1:])
            # Float32 output uncertainty below 0.5e-9 kg/kg or 0.0024 J/kg per state.
            atol = 2*(1.2*v/dt + 1.2*flow)*(5e-10 if field == "x" else .0024)
            np.testing.assert_allclose(1.2*v/dt*np.diff(values[i]), exchange, atol=atol, rtol=0)
