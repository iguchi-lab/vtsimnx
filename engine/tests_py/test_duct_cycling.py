"""Check the optional compressor duty at the solver output boundary."""
import datetime as dt

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("mode, outdoor, x", [
    ("COOLING", 27.5, .005), ("HEATING", 26.5, .005), ("COOLING", 27.5, .0215),
])
@pytest.mark.parametrize("minutes", [1, 5, 10, 60])
def test_low_load_power(mode, outdoor, x, minutes, tmp_path, monkeypatch):
    # The hourly case keeps the original outage. Short runs include a
    # restart after 50 minutes off, with possible recovery above Q_min.
    count = 10 if minutes == 60 else 120 // minutes
    end = dt.datetime(2000, 1, 1) + dt.timedelta(minutes=minutes * (count - 1))
    off = np.arange(count) == 4 if minutes == 60 else np.arange(count) * minutes % 60 >= 10

    def solve(flag):
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_CYCLING", flag)
        raw = fan_case(control="temperature_priority")
        raw["simulation"]["index"].update(timestep=minutes * 60, end=end.isoformat(), length=count)
        raw["nodes"][0].update(t=[outdoor] * count, x=[x] * count)
        raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
        raw["nodes"][2]["v"] = 0.
        for node in raw["nodes"][1:]:
            node["x"] = x
        for branch in raw["ventilation_branches"][-2:]:
            branch["area"] = .06
        raw["aircon"][0]["mode"] = ["OFF" if stopped else mode for stopped in off]
        out, art = run_from_raw(raw_config=raw, run_id=f"duty_{flag}", tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=True, add_surface=False, add_moisture_capacity=False)

        def series(name, key="AC"):
            return np.asarray(read_series(art, out, name, key), dtype=float)

        return raw["aircon"][0]["ac_spec"], series("aircon_power"), np.stack([
            series("aircon_sensible_heat"), series("aircon_latent_heat"),
            series("vent_flow_rate", "return->AC"), series("thermal_temperature"), series("humidity_x"),
            series("thermal_temperature", "room"), series("humidity_x", "room")])

    spec, before, ref = solve("0")
    _, after, state = solve("1")
    np.testing.assert_array_equal(state, ref)
    key = mode.lower()
    duty = (state[0] + state[1]) / (1000 * spec["Q"][key]["min"])
    fan = 1000 * spec["P_fan"][key]["rtd"] * state[2] / spec["V_inner"][key]["dsgn"]
    low = (duty > 0) & (duty < 1)
    assert low.any()
    assert np.all(state[2, off] == 0)
    assert np.all(before[off] == 0)
    np.testing.assert_array_equal(after[~low], before[~low])
    assert np.all(after[low] < before[low])
    np.testing.assert_allclose(after[low], (fan + duty * (before - fan))[low], atol=.001, rtol=0)
    if x > .02:
        assert np.max(state[1]) > 0
        if minutes == 1:
            assert np.any(duty >= 1)
