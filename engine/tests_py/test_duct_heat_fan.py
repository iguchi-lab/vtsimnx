"""Independent heat balance and fan operating point for a ducted unit."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("solver", ["sequential_hvac", "auto_hvac", "newton_hvac"])
def test_heat_driven_fan(solver, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    raw = fan_case(control="temperature_priority")
    ambient = [21, 19, 18, 15, 14, 17, 20, 15, 19, 18]
    raw["nodes"][0].update(t=ambient, x=[0.005] * 10)
    for node in raw["nodes"][1:]:
        node.update(x=0.005)
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = ["HEATING"] * 9 + ["OFF"]
    raw["nodes"][1]["thermal_mass"] = 240000.
    raw["nodes"][2]["thermal_mass"] = 25000.
    out, art = run_from_raw(raw_config=raw, run_id=solver, tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def series(name, key):
        return np.asarray(read_series(art, out, name, key))

    # Constant setpoint, no room storage. Above minimum and below rated heat.
    heat = (500. + 1.2 * 1006. * 0.02) * (27. - np.asarray(ambient[:-1]))
    np.testing.assert_allclose(series("thermal_temperature", "room")[:-1], 27., atol=1e-4)
    np.testing.assert_allclose(series("aircon_sensible_heat", "AC")[:-1], heat, atol=0.01)
    speed = heat / 7733.992
    rise = (series("vent_pressure", "AC") - series("vent_pressure", "return"))[:-1]
    # Independent low-pressure segment of the scaled fan curve.
    assert np.all((rise > 0.) & (rise < 200. * speed**2))
    expected = speed * (0.5222222222 - (0.5222222222 - 0.3777777778) * rise / (200. * speed**2))
    flow = series("vent_flow_rate", "return->AC")
    np.testing.assert_allclose(flow[:-1], expected, rtol=0.002, atol=1e-6)
    for key in ("AC->supply", "supply->room", "room->return"):
        np.testing.assert_allclose(series("vent_flow_rate", key), flow, rtol=0, atol=1e-6)
    assert abs(flow[-1]) < 1e-4
