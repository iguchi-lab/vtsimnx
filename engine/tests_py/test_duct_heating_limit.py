"""Duct heating, actual room temperature at capacity, and recovery of setpoint."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("dt,maximum", [(60, None), (3600, None), (3600, 9.)])
def test_duct_heating_limit(balance, dt, maximum, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_HEATING_LIMIT", "1")
    raw = fan_case(control="temperature_priority")
    raw["simulation"]["ventilation_balance"] = balance
    count = 3600 // dt
    outside = np.repeat([5, 2, 0, 20, 17, 3, 15, 19, 18, 20], count)
    modes = np.repeat(["HEATING"] * 6 + ["OFF", "HEATING", "HEATING", "HEATING"], count)
    raw["simulation"]["index"].update(timestep=dt, length=len(outside),
                                      end="2000-01-01T09:59:00" if dt == 60 else "2000-01-01T09:00:00")
    raw["nodes"][0].update(t=outside.tolist(), x=[0.005] * len(outside))
    for node in raw["nodes"][1:]:
        node["x"] = 0.005
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = modes.tolist()
    if maximum:
        raw["aircon"][0]["ac_spec"]["Q"]["heating"]["max"] = maximum
    out, art = run_from_raw(raw_config=raw, run_id="duct_limit", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def series(name, key):
        return np.asarray(read_series(art, out, name, key), dtype=float)

    storage = 240000. / dt
    loss = 500. + 1.2 * 1006. * 0.02
    rating = maximum * 1000 if maximum else 7733.992
    room = 27.
    expected = []
    for ambient, mode in zip(outside, modes):
        demand = storage * (27. - room) + loss * (27. - ambient)
        q = min(rating, max(0., demand)) if mode == "HEATING" else 0.
        room = (storage * room + loss * ambient + q) / (storage + loss)
        expected.append((room, q, 27. - room if mode == "HEATING" else 0.))
    temp, heat, unmet = np.asarray(expected).T
    assert temp.min() < 20. and temp[-1] == pytest.approx(27.)
    np.testing.assert_allclose(series("thermal_temperature", "room"), temp, rtol=0, atol=1e-4)
    np.testing.assert_allclose(series("aircon_sensible_heat", "AC"), heat, rtol=0, atol=0.01)
    np.testing.assert_allclose(series("aircon_temperature_unmet", "AC"), unmet, rtol=0, atol=1e-4)
    limited = heat == rating
    mdot = (series("vent_mass_flow_rate", "return->AC") if balance == "mass"
            else 1.2 * series("vent_flow_rate", "return->AC"))
    lift = series("thermal_temperature", "AC") - series("thermal_temperature", "return")
    np.testing.assert_allclose((mdot * 1006. * lift)[limited], rating, rtol=0, atol=0.01)
    assert out["metrics"]["aircon_capacity_recalc"] == 0
    assert out["metrics"]["auto_hvac"]["by_state"]["duct"]["accepted"] > 0
    assert "ductHeatingLimited=1" in (art / "solver.log").read_text()
