"""Independent water and enthalpy ledgers (#330), including zero and reversed flow."""
import numpy as np
import pytest

from .conftest import requires_solver
from .helpers import read_series, run_from_raw


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("source_type", [None, "vapor_injection", "external_source", "room_evaporation"])
@pytest.mark.parametrize("flow", [0.02, 0.0, -0.02])
def test_vapour_source_energy(solver_workdir, source_type, flow):
    # A scheduled source on the declared target, even when the branch reverses.
    g = np.array([0., 0.1, 0.1, 0., 0.2, 0.]) / 3600.
    enabled = [True, True, False, True, True, True]
    source = {"key": "outside->room", "vol": flow, "humidity_generation": g.tolist(),
              "enable": enabled}
    if source_type is not None:
        source["humidity_source_type"] = source_type
    # Independent, constant balanced ventilation; the generation branch is
    # counterbalanced by its partner when enabled, so total exchange is fixed.
    raw = {
        "simulation": {
            "index": {"start": "2026-01-01 00:00:00", "end": "2026-01-01 05:00:00",
                      "timestep": 3600, "length": 6},
            "tolerance": {"ventilation": 1e-9, "thermal": 1e-7, "convergence": 1e-7,
                          "coupling_humidity": 1e-10},
            "calc_flag": {"p": False, "t": True, "x": True, "c": False},
            "coupling": {"moisture_enabled": True, "moist_enthalpy_enabled": True},
        },
        "nodes": [{"key": "outside", "t": 25., "x": .008},
                  {"key": "room", "t": 25., "x": .008, "calc_t": True, "calc_x": True, "v": 30., "thermal_mass": 1.2 * 1006. * 30.},
                  {"key": "boundary", "t": 25., "x": .008}],
        "ventilation_branches": [
            source, {"key": "room->outside", "vol": flow, "enable": enabled},
            {"key": "boundary->room", "vol": .02}, {"key": "room->boundary", "vol": .02},
        ],
        "thermal_branches": [{"key": "outside->room", "conductance": 5.}],
    }
    out, art = run_from_raw(raw_config=raw, run_id="vapour_source", tmp_base_dir=solver_workdir,
                            add_surface=False, add_moisture_capacity=False)
    t = np.array(read_series(art, out, "thermal_temperature", "room"), dtype=float)
    x = np.array(read_series(art, out, "humidity_x", "room"), dtype=float)
    h = lambda t, x: 1006. * t + x * (2500800. + 1846. * t)
    h_room = h(t, x)
    m = 1.2 * (.02 + abs(flow) * np.array(enabled))
    g *= enabled
    water = 1.2 * 30. / 3600. * (x - np.r_[.008, x[:-1]]) - m * (.008 - x) - g
    injection = 0. if source_type == "room_evaporation" else g * (2500800. + 1846. * t)
    energy = (1.2 * 30. / 3600. * (h_room - np.r_[h(25., .008), h_room[:-1]])
              - m * (h(25., .008) - h_room) - 5. * (25. - t) - injection)
    assert np.max(abs(water)) < 2e-10
    assert np.max(abs(energy)) < 2e-3
    if source_type == "room_evaporation":
        assert min(t) < 24.
    else:
        assert np.max(abs(t - 25.)) < 1e-4
