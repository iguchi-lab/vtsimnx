"""One-room active heating constraint against an independent backward Euler solution."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


@pytest.mark.parametrize("size, flow, rating", [(6, 0.1, 3900.), (14, 0.2, 7300.)])
@pytest.mark.parametrize("solver", ["mass", "auto_hvac", None])
@pytest.mark.parametrize("pressure", [False, True])
def test_heating_constraint(size, flow, rating, solver, pressure, tmp_path, monkeypatch):
    if solver is None:
        monkeypatch.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", raising=False)
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    elif solver == "mass":
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    else:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    raw = case("temperature_priority", count=10)
    raw["simulation"]["index"].update(length=600, timestep=60, end="2000-01-01T09:59:00")
    raw["simulation"]["calc_flag"]["p"] = pressure
    if solver == "mass":
        raw["simulation"]["ventilation_balance"] = "mass"
    outside = np.repeat([5, 0, -2, 2, 8, 11, 5, 0, -3, 2], 60)
    raw["nodes"][0].update(t=outside.tolist(), x=[0.003] * 600)
    raw["nodes"][1].update(calc_p=pressure, p=0., t=18., x=0.005, thermal_mass=240000.)
    if pressure:
        raw["ventilation_branches"].append({"key": "room->outside || gap", "a": 1., "n": 1.5})
    raw["thermal_branches"][0]["conductance"] = 150.
    modes = ["HEATING"] * 240 + ["OFF"] * 120 + ["HEATING"] * 180 + ["OFF"] * 60
    spec = make_room_ac_spec(size, "CRIEPI")
    spec["latent_method"] = "rh95"
    raw["aircon"][0].update(model="CRIEPI", ac_spec=spec, vol=flow, pre_temp=21., mode=modes)
    out, art = run_from_raw(raw_config=raw, run_id=solver or "default", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)
    # Check the actual trajectory independently of the reference root.
    actual_t = np.asarray(read_series(art, out, "thermal_temperature", "room"), dtype=float)
    actual_x = np.asarray(read_series(art, out, "humidity_x", "room"), dtype=float)
    actual_q = np.asarray(read_series(art, out, "aircon_sensible_heat", "AC"), dtype=float)
    assert np.all((actual_q >= 0.) & (actual_q <= rating + .03))
    np.testing.assert_allclose(actual_q[np.asarray(modes) == "OFF"], 0., rtol=0, atol=1e-8)
    np.testing.assert_allclose(4000.*np.diff(actual_t, prepend=18.) + (150.+.06*1006.)*(actual_t-outside),
                               actual_q/(1.+1846.*actual_x/1006.), rtol=0, atol=.03)
    # Balance with fixed outdoor ventilation, including the two off periods.
    storage = 240000. / 60
    loss = 150. + 1.2 * 0.05 * 1006.
    room = 18.
    humidity = .005
    expected = []
    for ambient, mode in zip(outside, modes):
        demand = storage * (21. - room) + loss * (21. - ambient)
        # Indoor humidity changes by outdoor exchange only. Keep dry cp
        # for the room and limit the unit by the actual enthalpy lift.
        humidity = (48./60 * humidity + .06 * .003) / (48./60 + .06)
        ratio = 1. + 1846. * humidity / 1006.
        q = min((rating - .0005) / ratio, max(0., demand)) if mode == "HEATING" else 0.
        room = (storage * room + loss * ambient + q) / (storage + loss)
        expected.append((room, q * ratio, humidity))
    temperature, heat, humidity = np.array(expected).T
    np.testing.assert_allclose(read_series(art, out, "humidity_x", "room"),
                               humidity, rtol=0, atol=1e-8)
    np.testing.assert_allclose(read_series(art, out, "thermal_temperature", "room"),
                               temperature, rtol=0, atol=1e-4)
    np.testing.assert_allclose(read_series(art, out, "aircon_sensible_heat", "AC"),
                               heat, rtol=0, atol=0.01)
    supply = np.asarray(read_series(art, out, "thermal_temperature", "AC"))
    mass = np.asarray(read_series(art, out, "vent_mass_flow_rate", "AC->room"))
    delivered = mass * (1006. + 1846. * humidity) * (supply - temperature)
    np.testing.assert_allclose(delivered, heat, atol=.03, rtol=0)
    assert np.max(delivered) <= rating + .03
    power, cop = (np.asarray(read_series(art, out, name, "AC"))
                  for name in ("aircon_power", "aircon_cop"))
    np.testing.assert_allclose(power * cop, heat, atol=.02, rtol=0)
    assert out["metrics"]["aircon_recalc_total"] == 0


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("flow", [0.05, 0.1])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("solver", ["mass", "auto_hvac", None])
def test_moist_heating_capacity_preserves_balances(dt, flow, pressure, solver,
                                                   tmp_path, monkeypatch):
    """Capacity-limited CRIEPI startup: independent moist enthalpy and BE balance."""
    if solver is None:
        monkeypatch.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", raising=False)
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    elif solver == "mass":
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    else:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    modes = ["HEATING", "HEATING", "OFF", "HEATING", "HEATING", "OFF"]
    length = len(modes)
    rating, initial, ambient, x = 3900., 15., 12., 0.007
    raw = case("temperature_priority", count=length, x=x, outside_t=ambient, moist=True)
    start = datetime(2000, 1, 1)
    raw["simulation"]["index"].update(
        timestep=dt, length=length,
        end=(start + timedelta(seconds=dt * (length - 1))).isoformat())
    raw["simulation"]["calc_flag"]["p"] = pressure
    if solver == "mass":
        raw["simulation"]["ventilation_balance"] = "mass"
    raw["nodes"][1].update(t=initial, x=x, thermal_mass=240000.)
    if pressure:
        raw["nodes"][1].update(calc_p=True, p=0.)
        raw["ventilation_branches"].append({"key": "room->outside || gap", "a": 1., "n": 1.5})
    raw["thermal_branches"][0]["conductance"] = 500.
    spec = make_room_ac_spec(6, "CRIEPI")
    spec["latent_method"] = "rh95"
    raw["aircon"][0].update(model="CRIEPI", ac_spec=spec, vol=flow, pre_temp=21., mode=modes)
    out, art = run_from_raw(raw_config=raw, run_id="moist-heating", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def series(field, key="AC"):
        return np.asarray(read_series(art, out, field, key))

    def h(t, humidity):
        return 1006*t + (2500800 + 1846*t)*humidity

    room, supply = (series("thermal_temperature", key) for key in ("room", "AC"))
    xr, xs = (series("humidity_x", key) for key in ("room", "AC"))
    mass_flow = series("vent_mass_flow_rate", "AC->room")
    heat, latent = series("aircon_sensible_heat"), series("aircon_latent_heat")
    active = np.asarray(modes) == "HEATING"
    independent_heat = mass_flow * (h(supply, xs) - h(room, xr))
    np.testing.assert_allclose(series("aircon_power") * series("aircon_cop"),
                               independent_heat, atol=.03, rtol=0)
    assert len(room) == length
    np.testing.assert_allclose(xr, x, atol=1e-8, rtol=0)
    np.testing.assert_allclose(xs[active], xr[active], atol=1e-8, rtol=0)
    np.testing.assert_allclose(latent, 0., atol=1e-8, rtol=0)
    assert np.all(heat <= rating + 0.02)
    np.testing.assert_allclose(mass_flow[active], 1.2*flow, atol=1e-8, rtol=0)
    assert np.all(supply[active] <= 60.)
    np.testing.assert_allclose(heat[~active], 0., atol=1e-8, rtol=0)
    np.testing.assert_allclose(heat, independent_heat, atol=0.02, rtol=0)
    assert np.all(room[active] < 21.)

    # Moist air storage: the configured dry heat capacity plus vapour heat
    # capacity. The same x at both ends makes the latent reference cancel.
    storage = 240000. + 48. * 1846. * x
    loss = 500. + 0.06 * (1006. + 1846. * x)
    temperature = initial
    expected = []
    expected_heat = []
    coil = 1.2 * flow * (1006. + 1846. * x)
    for on in active:
        # Solve the room balance with Q = min(rating, coil*(60 - T_room)).
        rhs = storage/dt*temperature + loss*ambient
        diagonal = storage/dt + loss
        at_guard = (rhs + coil*60.) / (diagonal + coil)
        ceiling = min(rating, coil*(60. - at_guard))
        q = ceiling if on else 0.
        temperature = (rhs + q) / diagonal
        expected.append(temperature)
        expected_heat.append(q)
    np.testing.assert_allclose(heat, expected_heat, atol=0.03, rtol=0)
    np.testing.assert_allclose(room, expected, atol=1e-4, rtol=0)
    residual = storage/dt*np.diff(room, prepend=initial) + loss*(room-ambient) - independent_heat
    np.testing.assert_allclose(residual, 0., atol=0.03, rtol=0)
    water = 48./dt*np.diff(xr, prepend=x) - 0.06*(x-xr) - mass_flow*(xs-xr)
    np.testing.assert_allclose(water, 0., atol=5e-9, rtol=0)
