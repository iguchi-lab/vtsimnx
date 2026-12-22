"""Opposite-mode trial outlets at a scheduled duct start (#398)."""
from datetime import datetime, timedelta
import json

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("dt", [120, 300])
@pytest.mark.parametrize("delay", [0, 1])
@pytest.mark.parametrize("mode,initial,kind", [
    ("COOLING", 20., "hot_outlet_off_retry"),
    ("HEATING", 34., "cold_outlet_off_retry"),
])
def test_opposite_start(dt, delay, mode, initial, kind, tmp_path):
    raw = fan_case(control="temperature_priority")
    start = datetime(2000, 1, 1)
    raw["simulation"]["index"].update(timestep=dt, end=(start+timedelta(seconds=9*dt)).isoformat())
    raw["aircon"][0]["mode"] = ["OFF"]*delay + [mode]*(10-delay)
    for node in raw["nodes"]:
        node.update(t=initial, x=.006)
    raw["nodes"][1].update(thermal_mass=5e6, calc_p=False)
    out, art = run_from_raw(raw_config=raw, run_id="startup", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)
    assert kind in json.dumps(out["timestep_retry_diagnostics"])
    # A rejected numerical root cannot supply a physical load or a reverse
    # outlet. An independently accepted free-temperature PTX root is the
    # proof for the OFF command; the actual OFF attempt is still audited.
    events = out["timestep_retry_diagnostics"]["events"]
    reverse = [event for event in events if event.get("kind") == kind]
    assert reverse
    assert all(event["accepted"] for event in reverse)
    probes = [event for event in reverse if event.get("basis") == "accepted_ptx_free_temperature"]
    assert probes
    for event in probes:
        assert abs(event["free_temperature_c"] - initial) <= 1e-5
        error = event["free_temperature_c"] - event["target_temperature_c"]
        signed_error = error if mode == "HEATING" else -error
        assert signed_error > event["temperature_tolerance_k"]
    # All boundary conditions equal the initial state. No sensible or water
    # source exists, so the rejected trial must leave the room unchanged.
    for field, key, expected, tol in [
        ("aircon_power", "AC", 0., 0.),
        ("aircon_sensible_heat", "AC", 0., 0.),
        ("aircon_latent_heat", "AC", 0., 0.),
        ("thermal_temperature", "room", initial, 1e-5),
        ("humidity_x", "room", .006, 1e-8),
    ]:
        np.testing.assert_allclose(read_series(art, out, field, key), expected, rtol=0, atol=tol)
