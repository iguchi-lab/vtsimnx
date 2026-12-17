"""Check the optional compressor duty at the solver output boundary."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("mode, outdoor", [("COOLING", 27.5), ("HEATING", 26.5)])
def test_low_load_power(mode, outdoor, tmp_path, monkeypatch):
    def solve(flag):
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_CYCLING", flag)
        raw = fan_case(control="temperature_priority")
        raw["simulation"]["index"].update(timestep=3600, end="2000-01-01T09:00:00")
        raw["nodes"][0].update(t=[outdoor] * 10, x=[.005] * 10)
        raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
        raw["nodes"][2]["v"] = 0.
        for node in raw["nodes"][1:]:
            node["x"] = .005
        for branch in raw["ventilation_branches"][-2:]:
            branch["area"] = .06
        raw["aircon"][0]["mode"] = [mode] * 4 + ["OFF"] + [mode] * 5
        out, art = run_from_raw(raw_config=raw, run_id=f"duty_{flag}", tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=True, add_surface=False, add_moisture_capacity=False)

        def series(name, key="AC"):
            return np.asarray(read_series(art, out, name, key), dtype=float)

        return raw["aircon"][0]["ac_spec"], series("aircon_power"), np.stack([
            series("aircon_sensible_heat"), series("aircon_latent_heat"),
            series("vent_flow_rate", "return->AC"), series("thermal_temperature"), series("humidity_x")])

    spec, before, ref = solve("0")
    _, after, state = solve("1")
    np.testing.assert_array_equal(state, ref)
    key = mode.lower()
    duty = (state[0] + state[1]) / (1000 * spec["Q"][key]["min"])
    fan = 1000 * spec["P_fan"][key]["rtd"] * state[2] / spec["V_inner"][key]["dsgn"]
    active = duty > 0
    assert active.any() and duty.max() < 1
    assert before[4] == after[4] == 0
    assert np.all(after[active] < before[active])
    np.testing.assert_allclose(after[active], (fan + duty * (before - fan))[active], atol=.001)
