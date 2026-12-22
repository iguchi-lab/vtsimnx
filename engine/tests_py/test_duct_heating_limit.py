"""Duct heating, actual room temperature at capacity, and recovery of setpoint."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("dt,maximum", [(60, None), (300, None), (600, None), (3600, None), (3600, 9.)])
@pytest.mark.parametrize("variable", [False, True])
@pytest.mark.parametrize("standard", [False, True])
def test_duct_heating_limit(balance, dt, maximum, variable, standard, tmp_path, monkeypatch):
    if not standard:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_HEATING_LIMIT", "1")
    raw = fan_case(control="temperature_priority")
    raw["simulation"]["ventilation_balance"] = balance
    count = 3600 // dt
    outside = np.repeat([5, 2, 0, 20, 17, 3, 15, 19, 18, 20], count)
    modes = np.repeat(["HEATING"] * 6 + ["OFF", "HEATING", "HEATING", "HEATING"], count)
    end = datetime(2000, 1, 1) + timedelta(seconds=(len(outside)-1)*dt)
    raw["simulation"]["index"].update(timestep=dt, length=len(outside), end=end.isoformat())
    outdoor_x = (np.repeat([.004, .003, .002, .007, .006, .004, .005, .008, .007, .009], count)
                 if variable else np.full(len(outside), .005))
    raw["nodes"][0].update(t=outside.tolist(), x=outdoor_x.tolist())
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
    humidity = .005
    room = 27.
    expected = []
    for ambient, mode, xo in zip(outside, modes, outdoor_x):
        humidity = (48./dt * humidity + .024 * xo) / (48./dt + .024)
        ratio = 1. + 1846. * humidity / 1006.
        demand = storage * (27. - room) + loss * (27. - ambient)
        q = min(rating / ratio, max(0., demand)) if mode == "HEATING" else 0.
        room = (storage * room + loss * ambient + q) / (storage + loss)
        expected.append((room, q * ratio, 27. - room if mode == "HEATING" else 0., humidity))
    temp, heat, unmet, xr = np.asarray(expected).T
    ratio = 1. + 1846. * xr / 1006.
    np.testing.assert_allclose(series("humidity_x", "room"), xr, rtol=0, atol=1e-8)
    assert temp.min() < 20. and temp[-1] == pytest.approx(27.)
    np.testing.assert_allclose(series("thermal_temperature", "room"), temp, rtol=0, atol=1e-4)
    np.testing.assert_allclose(series("aircon_sensible_heat", "AC"), heat, rtol=0, atol=0.01)
    np.testing.assert_allclose(series("aircon_temperature_unmet", "AC"), unmet, rtol=0, atol=1e-4)
    np.testing.assert_allclose(series("aircon_power", "AC") * series("aircon_cop", "AC"),
                               heat, atol=.02, rtol=0)
    limited = np.isclose(heat, rating, atol=.001, rtol=0)
    assert limited.any()
    mdot = (series("vent_mass_flow_rate", "return->AC") if balance == "mass"
            else 1.2 * series("vent_flow_rate", "return->AC"))
    lift = series("thermal_temperature", "AC") - series("thermal_temperature", "return")
    np.testing.assert_allclose(mdot * 1006. * lift, heat / ratio, rtol=0, atol=.01)
    xi, xs = series("humidity_x", "return"), series("humidity_x", "AC")
    np.testing.assert_allclose(xi[limited], xr[limited], rtol=0, atol=1e-8)
    np.testing.assert_allclose(xs[limited], xi[limited], rtol=0, atol=1e-8)
    air_side = mdot*(1006. + 1846.*xi)*lift
    np.testing.assert_allclose(air_side, heat, rtol=0, atol=.02)
    # The old zero capacity-recalc and auto_hvac dispatch counters
    # described a now removed solver. Test the binding capacity and
    # complete accepted PTX state instead, without changing any of the
    # independent temperature, moisture, flow or energy tolerances above.
    actual_heat = series("aircon_sensible_heat", "AC")
    actual_unmet = series("aircon_temperature_unmet", "AC")
    heating = modes == "HEATING"
    np.testing.assert_allclose(actual_heat[limited], rating, rtol=0, atol=.01)
    assert np.all(actual_heat <= rating + .01)
    assert np.all(actual_heat >= -.01)
    assert np.all(np.abs(actual_heat[~heating]) <= .01)
    under_target = heating & (actual_unmet > 1e-4)
    np.testing.assert_allclose(actual_heat[under_target], rating, rtol=0, atol=.01)
    active = actual_heat > .01
    assert np.all(mdot[active] > 0.) and np.all(lift[active] > 0.)

    # Every output timestep must have a direct, accepted PTX trial AND
    # the ordinary independent state-acceptance check. Provisional or
    # rejected trials, including capacity searches, do not count.
    completed = []
    accepted = []
    state_checked = False
    for line in (art / "solver.log").read_text().splitlines():
        if "[beta-coupling]" in line and "accepted=1" in line:
            assert "direct=1" in line
            assert " newton_hvac " in line or " newton_moist_coupled " in line
            if "controlOnly=0" in line and "provisional=none" in line:
                accepted.append(line)
        if "[受入検査]" in line and "最終状態整合:" in line:
            state_checked = True
        if "タイムステップ終了" in line:
            assert accepted and state_checked, line
            completed.append(any("ductHeatingLimited=1" in trial for trial in accepted))
            accepted = []
            state_checked = False
    assert len(completed) == len(outside)
    assert any(completed), "no accepted binding duct heating constraint"
