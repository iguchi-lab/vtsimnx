"""Duct cooling at finite total capacity with a separate return and supply."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


@pytest.mark.parametrize("coupled, variable, standard", [
    (True, False, False), (False, False, False), (True, True, False),
    (True, False, True), (True, True, True),
])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("method,x,dt,maximum", [
    ("rh95", .005, 3600, None),
    ("rh95", .018, 3600, None),
    ("bf", .018, 3600, 8.),
    ("coil_aoaf", .018, 3600, None),
    ("rh95", .018, 60, None),
    ("rh95", .018, 300, None),
    ("rh95", .018, 600, None),
])
def test_duct_cooling_limit(coupled, variable, balance, method, x, dt, maximum, standard, tmp_path, monkeypatch):
    if not standard:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_COOLING_LIMIT", "1")
    raw = fan_case(method, control="temperature_priority")
    raw["simulation"]["coupling"]["moisture_enabled"] = coupled
    raw["simulation"]["ventilation_balance"] = balance
    outside = [43, 45, 44, 36, 33, 45, 44, 35, 33, 34]
    if dt == 3600 and method == "rh95":
        outside[0] = 41  # sensible demand only 7338 W, dehumidification can bind
    modes = ["COOLING"] * 4 + ["OFF"] + ["COOLING"] * 5
    end = datetime(2000, 1, 1) + timedelta(seconds=(len(outside)-1)*dt)
    raw["simulation"]["index"].update(timestep=dt, end=end.isoformat())
    outdoor_x = [x] * len(outside)
    if variable:
        outdoor_x[2:6] = [.006, .004, .008, .019]
        outdoor_x[7:] = [.012, .007, .016]
    raw["nodes"][0].update(t=outside, x=outdoor_x)
    for node in raw["nodes"][1:]:
        node["x"] = x
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = modes
    if maximum:
        raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"] = maximum
    out, art = run_from_raw(raw_config=raw, run_id="duct_cooling", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def series(name, key="AC"):
        return np.asarray(read_series(art, out, name, key), dtype=float)

    room = series("thermal_temperature", "room")
    supply = series("thermal_temperature")
    inlet = series("thermal_temperature", "return")
    xs = series("humidity_x")
    xi = series("humidity_x", "return")
    sensible = series("aircon_sensible_heat")
    latent = series("aircon_latent_heat")
    total = sensible + latent
    np.testing.assert_allclose(series("aircon_power") * series("aircon_cop"),
                               total, atol=.02, rtol=0)
    rating = maximum * 1000 if maximum else 7664.646
    on = np.asarray(modes) == "COOLING"
    limited = on & (room > 27.0001)
    assert limited[1] and limited[5] and total[4] == 0.
    if outside[0] == 41:
        assert limited[0] == (x > .01)
        if x < .01:
            assert sensible[0] == pytest.approx(7338.016 * (1. + 1846.*x/1006.), abs=.01)
    assert np.all(total <= rating + .01)
    np.testing.assert_allclose(total[limited], rating, rtol=0, atol=.01)
    np.testing.assert_allclose(series("aircon_temperature_unmet")[on], room[on] - 27., rtol=0, atol=1e-4)
    if dt == 3600:
        assert room[-1] == pytest.approx(27.) and total[-1] < rating
    if variable:
        assert np.ptp(xi[on]) > 1e-5
    elif x > .01:
        assert latent[limited].max() > 100.
    else:
        np.testing.assert_allclose(latent, 0., atol=1e-8, rtol=0)
    # Independent room storage, equipment sensible heat and condensate balances.
    loss = 500. + 1.2 * 1006. * .02
    demand = loss * (outside - room) - 240000. / dt * np.diff(np.r_[27., room])
    mass = (series("vent_mass_flow_rate", "return->AC") if balance == "mass"
            else 1.2 * series("vent_flow_rate", "return->AC"))
    dry = mass * 1006. * (inlet - supply)
    np.testing.assert_allclose(dry, demand, rtol=0, atol=.02)
    cp = 1006. + 1846. * (xi + xs) / 2.
    np.testing.assert_allclose(sensible, mass * cp * (inlet - supply), rtol=0, atol=.02)
    removal = mass * np.maximum(0., xi - xs)
    np.testing.assert_allclose(latent, removal * (2500800. + 923. * (inlet + supply)), rtol=0, atol=.03)
    if coupled:
        xr = series("humidity_x", "room")
        storage = 48. / dt * np.diff(xr, prepend=x)
        residual = storage - .024 * (np.asarray(outdoor_x) - xr) + removal
        np.testing.assert_allclose(residual, 0., atol=3e-8, rtol=0)
    assert np.all(vapor_pressure_from_humidity_ratio_pa(xs[on]) <= saturation_vapor_pressure_pa(supply[on]))
    # The coil limit is the air-side enthalpy drop before liquid drain correction.
    def h(t, humidity):
        return 1006.*t + (2500800. + 1846.*t)*humidity

    air_side = mass*(h(inlet, xi)-h(supply, xs))
    np.testing.assert_allclose(air_side, total, atol=.05, rtol=0)
    np.testing.assert_allclose(air_side[limited], rating, atol=.05, rtol=0)
    assert "ductCoolingLimited=1" in (art / "solver.log").read_text()
    # One additional capacity pass is possible as return humidity settles.
    assert out["metrics"]["aircon_capacity_recalc"] <= 1


def test_duct_cooling_retries_at_higher_speed_before_relaxing_room(tmp_path, monkeypatch):
    """Wet return following a dry start. Higher airflow alone restores feasibility."""
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_COOLING_LIMIT", "1")
    raw = fan_case(control="temperature_priority")
    raw["nodes"][0].update(t=[40.35] * 2 + [34.] * 8, x=[.018] * 10)
    for node in raw["nodes"][1:]:
        node["x"] = .005
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    out, art = run_from_raw(raw_config=raw, run_id="duct_boost", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)
    flow = read_series(art, out, "vent_flow_rate", "return->AC")
    room = read_series(art, out, "thermal_temperature", "room")
    sensible = read_series(art, out, "aircon_sensible_heat", "AC")
    latent = read_series(art, out, "aircon_latent_heat", "AC")
    assert flow[1] > flow[0]
    assert room[1] == pytest.approx(27., abs=1e-5)
    assert latent[1] > 0. and sensible[1] + latent[1] <= 7664.646


@pytest.mark.parametrize("standard", [False, True])
def test_default_capacity_boost_retains_airflow_and_room_balance(standard, tmp_path, monkeypatch):
    """#295: actual capacity retry, not just the predicate selecting fan ownership."""
    import os

    for name in tuple(os.environ):
        if name.startswith("VTSIMNX_BETA_"):
            monkeypatch.delenv(name)
    if not standard:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    raw = fan_case(control="temperature_priority")
    outdoor = np.array([37.] * 2 + [30.] * 8)
    raw["nodes"][0].update(t=outdoor.tolist(), x=[.022] * 10)
    for node in raw["nodes"][1:]:
        node["x"] = .010
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    spec = raw["aircon"][0]["ac_spec"]
    for field in ("Q", "P"):
        for values in spec[field].values():
            for key in values:
                values[key] *= .3
    out, art = run_from_raw(raw_config=raw, run_id="capacity_boost_default",
                            tmp_base_dir=tmp_path, add_aircon=True, add_capacity=True,
                            add_surface=False, add_moisture_capacity=False, log_verbosity=1)

    def series(name, key="AC"):
        return np.asarray(read_series(art, out, name, key), dtype=float)

    # The unified PTX path can enforce the same capability bound without
    # first overshooting it to trigger the legacy fan retry. Retain evidence
    # of actual capacity-limited operation and every independent balance below.
    log = (art / "solver.log").read_text()
    assert ("ductCoolingLimited=1" in log or
            (not standard and "能力判定: 最大側風量で要求設定を再評価" in log))
    room = series("thermal_temperature", "room")
    flow = series("vent_flow_rate", "return->AC")
    sensible = series("aircon_sensible_heat")
    latent = series("aircon_latent_heat")
    total = sensible + latent
    rating = 1000 * spec["Q"]["cooling"]["rtd"]
    assert np.all(flow[:9] > 0.)
    assert np.all(room[:2] > 27. + 1.)
    np.testing.assert_allclose(room[3:9], 27., atol=.001, rtol=0)
    assert np.all(total <= rating * 1.001 + 1.01)
    assert total[-1] == 0. and series("aircon_power")[-1] == 0.
    assert abs(flow[-1]) < 1e-4
    # Independent sensible room balance using actual flow and temperatures.
    storage = 240000. / 3600 * np.diff(room, prepend=27.)
    supply = series("thermal_temperature", "supply")
    delivered = 1.2 * 1006. * (
        series("vent_flow_rate", "supply->room") * supply
        - series("vent_flow_rate", "room->return") * room)
    loss = (500. + 1.2 * 1006. * .02) * (outdoor - room)
    np.testing.assert_allclose(storage - loss - delivered, 0., atol=.02, rtol=0)
    x = series("humidity_x", "room")
    water = 1.2 * 40 / 3600 * np.diff(x, prepend=.010) - 1.2 * (
        .02 * (.022 - x) + series("vent_flow_rate", "supply->room") * series("humidity_x", "supply")
        - series("vent_flow_rate", "room->return") * x)
    np.testing.assert_allclose(water, 0., atol=5e-9, rtol=0)
