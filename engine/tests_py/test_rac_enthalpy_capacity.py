"""RAC equipment enthalpy limits must not depend on pressure solving."""
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case, connected_two_ac_case
from vtsimnx.models.room_ac import make_room_ac_spec


# Keep the physical contract executable without an old solver. The historical
# comparison remains a separate, mandatory pytest item with its original tolerances.
verification_cases = pytest.mark.parametrize("verification", ("physics", "legacy_comparison"))


def _h(t, humidity):
    return 1006*t + (2500800 + 1846*t)*humidity


def _configure_room(raw, dt, pressure, initial, x, conductance, flow, target, modes, method):
    start = datetime(2000, 1, 1)
    raw["simulation"]["index"].update(
        length=len(modes), timestep=dt,
        end=(start + timedelta(seconds=dt * (len(modes) - 1))).isoformat())
    raw["simulation"]["calc_flag"]["p"] = pressure
    raw["nodes"][1].update(t=initial, x=x, thermal_mass=240000.)
    if pressure:
        raw["nodes"][1].update(calc_p=True, p=0.)
        raw["ventilation_branches"].append(
            {"key": "room->outside || gap", "a": 1., "n": 1.5})
    raw["thermal_branches"][0]["conductance"] = conductance
    spec = make_room_ac_spec(6, "RAC")
    spec["latent_method"] = method
    raw["aircon"][0].update(model="RAC", ac_spec=spec, vol=flow,
                            pre_temp=target, mode=modes)


def _run(raw, solver, tmp_path, monkeypatch):
    if solver is None:
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    else:
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    return run_from_raw(raw_config=deepcopy(raw), run_id=solver or "default",
                        tmp_base_dir=tmp_path, add_aircon=True,
                        add_capacity=True, add_surface=False, add_moisture_capacity=False)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("mode, flow, rating, target, ambient, initial, x, guard", [
    ("HEATING", 0.20, 3900., 21., 12., 21., 0.007, 60.),
    ("COOLING", 0.20, 2800., 26., 34., 26., 0.003, 5.),
    ("HEATING", 0.05, 3900., 21., 12., 15., 0.007, 60.),
    ("HEATING", 0.10, 3900., 21., 12., 15., 0.007, 60.),
    ("COOLING", 0.05, 2800., 26., 34., 32., 0.003, 5.),
    ("COOLING", 0.15, 2800., 26., 34., 32., 0.003, 5.),
])
@verification_cases
def test_rac_enthalpy_capacity_independent_of_pressure(
        dt, pressure, mode, flow, rating, target, ambient, initial,
        x, guard, tmp_path, monkeypatch, verification):
    # Deliberately isolate the beta coupling load definition from the
    # direct cooling/heating active constraint. Use the dry heat network and
    # dry cooling coil; the equipment enthalpy still includes vapour cp.
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    partial = initial == target
    modes = [mode] * 5 + ["OFF"] if partial else [mode, mode, "OFF", mode, mode, "OFF"]
    raw = case("temperature_priority", count=len(modes), x=x,
               outside_t=ambient, moist=False)
    conductance = 50. if partial else 500.
    _configure_room(raw, dt, pressure, initial, x, conductance, flow, target, modes, "rh95")

    def solve(solver):
        out, art = _run(raw, solver, tmp_path, monkeypatch)
        if solver == "auto_hvac" or (solver is None and pressure):
            stats = out["metrics"]["auto_hvac"]
            assert stats["steps"] == len(modes)
            assert stats["final_coupled"] == len(modes)
            assert stats["final_sequential"] == 0
            assert stats["sequential"] + stats["newton_selected"] == len(modes)
            assert stats["newton_attempted"] == stats["newton_accepted"] + stats["fallback"]
            if not pressure:
                assert stats["sequential"] == len(modes)
            elif partial:
                assert stats["by_state"]["single"]["accepted"] > 0, stats
        return _check_room(out, art, modes, mode, x, flow, rating, target, ambient,
                           initial, guard, dt, conductance, partial, solver != "0", solver == "auto_hvac")

    if verification == "physics":
        with monkeypatch.context() as env:
            env.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS")
            solve(None)
        solve("auto_hvac")
        return

    legacy = solve("0")
    reference = solve("sequential_hvac")
    actual = solve("auto_hvac")
    # With a dry coil the only missing term is vapour sensible heat.
    ratio = 1. + 1846.*x/1006.
    if partial or flow == 0.05:
        np.testing.assert_allclose(reference["room"][0], legacy["room"][0], atol=1e-4, rtol=0)
        np.testing.assert_allclose(reference["sensible"][0], legacy["sensible"][0]*ratio,
                                   atol=0.03, rtol=0)
    else:
        # The legacy equipment state can exceed the rated enthalpy lift
        # despite a reported dry load at or just below the cap.
        on = np.asarray(modes) == mode
        assert np.all(legacy["sensible"][0][on]*ratio > rating)
        sign = 1. if mode == "HEATING" else -1.
        assert np.all(sign*(legacy["room"][0][on]-reference["room"][0][on]) > 0.)
    for key, (values, tolerance) in actual.items():
        np.testing.assert_allclose(values, reference[key][0], rtol=0, atol=tolerance,
                                   equal_nan=False, err_msg=key)


def _check_room(out, art, modes, mode, x, flow, rating, target, ambient,
                initial, guard, dt, conductance, partial, enthalpy, coupled):
    def series(field, key="AC"):
        return np.asarray(read_series(art, out, field, key))

    room, supply = (series("thermal_temperature", key) for key in ("room", "AC"))
    xr, xs = (series("humidity_x", key) for key in ("room", "AC"))
    mass = series("vent_mass_flow_rate", "AC->room")
    sensible, latent = series("aircon_sensible_heat"), series("aircon_latent_heat")
    active = np.asarray(modes) == mode
    sign = 1. if mode == "HEATING" else -1.
    q = sensible + latent
    assert len(room) == len(modes)
    np.testing.assert_allclose(xr, x, atol=1e-8, rtol=0)
    np.testing.assert_allclose(xs[active], xr[active], atol=1e-8, rtol=0)
    np.testing.assert_allclose(latent, 0., atol=1e-8, rtol=0)
    np.testing.assert_allclose(mass[active], 1.2*flow, atol=1e-8, rtol=0)
    lift = _h(supply, xs)-_h(room, xr) if enthalpy else 1006.*(supply-room)
    np.testing.assert_allclose(q, sign*mass*lift, atol=0.02, rtol=0)
    np.testing.assert_allclose(q[~active], 0., atol=1e-8, rtol=0)
    assert np.all(q[active] <= rating + 0.02)
    assert np.all(sign*(guard-supply[active]) >= -1e-5)

    # Independently compute the largest attainable equipment enthalpy load
    # from the dry room equation, setpoint, rated cap and numerical T guard.
    # The room transports dry cp; the machine transports moist enthalpy.
    storage = 240000./dt
    loss = conductance + 0.06*1006.
    g = 1.2*flow*1006.
    ratio = (1006. + 1846.*x)/1006. if enthalpy else 1.
    prev = np.r_[initial, room[:-1]]
    t_at_guard = (storage*prev + loss*ambient + g*guard)/(storage+loss+g)
    q_guard = sign*g*(guard-t_at_guard)*ratio
    q_request = sign*(storage*(target-prev)+loss*(target-ambient))*ratio
    q_expected = np.maximum(0., np.minimum(rating, np.minimum(q_guard, q_request)))
    q_expected[~active] = 0.
    if coupled:
        np.testing.assert_allclose(q, q_expected, atol=.03, rtol=0)
    assert np.all(q <= q_expected + 0.03)
    # The existing capacity search full acceptance width is 1 W + 0.1% Qmax;
    # do not demand a new, tighter root solver as part of this correction.
    assert np.all(q_expected - q <= 1. + 0.001*rating + 0.03)
    if partial:
        assert np.all((q_expected[active] > 0.) & (q_expected[active] < rating))
        np.testing.assert_allclose(room[active], target, atol=1e-4, rtol=0)
    elif flow == 0.05:
        np.testing.assert_allclose(supply[active], guard, atol=1e-4, rtol=0)
    else:
        assert np.all(q_expected[active] == rating)

    dry_advection = mass*1006.*(supply-room)
    np.testing.assert_allclose(
        storage*(room-prev)+loss*(room-ambient)-dry_advection,
        0., atol=0.03, rtol=0)
    water = 48./dt*np.diff(xr, prepend=x)-0.06*(x-xr)-mass*(xs-xr)
    np.testing.assert_allclose(water, 0., atol=5e-9, rtol=0)
    power = series("aircon_power")
    assert power.shape == room.shape and np.isfinite(power).all()
    assert np.all(power[active] > 0.)
    np.testing.assert_allclose(power[~active], 0., atol=1e-8, rtol=0)
    return {"room": (room, 1e-4), "supply": (supply, 1e-4),
            "room_x": (xr, 1e-8), "supply_x": (xs, 1e-8), "mass": (mass, 1e-8),
            "sensible": (sensible, 0.03), "latent": (latent, 1e-8), "power": (power, 0.01)}


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("method", ["rh95", "coil_aoaf"])
@pytest.mark.parametrize("ua", [125., 450.])
@verification_cases
def test_wet_rac_enthalpy(dt, pressure, method, ua, tmp_path, monkeypatch, verification):
    """Independent equipment, dry room and water ledgers across humidity changes."""
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    outside = np.array([.018, .018, .010, .008, .018, .018])
    raw = case("temperature_priority", count=len(outside), x=.016, outside_t=34., moist=False)
    _configure_room(raw, dt, pressure, 26., .016, ua, .15, 26.,
                    ["COOLING"] * 5 + ["OFF"], method)
    raw["nodes"][0]["x"] = outside.tolist()
    active = np.arange(len(outside)) < 5

    def solve(mode):
        out, art = _run(raw, mode, tmp_path, monkeypatch)

        def series(field, key="AC"):
            a = np.asarray(read_series(art, out, field, key))
            assert a.shape == outside.shape and np.isfinite(a).all()
            return a

        t = series("thermal_temperature", "room")
        x = series("humidity_x", "room")
        ts, xs = series("thermal_temperature"), series("humidity_x")
        m = series("vent_mass_flow_rate", "AC->room")
        sens, lat = series("aircon_sensible_heat"), series("aircon_latent_heat")
        power = series("aircon_power")
        q = sens + lat
        assert np.all(power[active] > 0.) and power[-1] == 0.
        assert np.max(lat) > 1. and np.all(lat >= 0.)
        assert np.all(xs[active] <= x[active] + 1e-8)
        assert np.all(q <= 2800.03) and q[-1] == 0.
        np.testing.assert_allclose(m[active], .18, atol=1e-8, rtol=0)
        np.testing.assert_allclose(q, m*(_h(t, x)-_h(ts, xs)), atol=.03, rtol=0)
        water = 48./dt*np.diff(x, prepend=.016) - .06*(outside-x) - m*(xs-x)
        heat = 240000./dt*np.diff(t, prepend=26.) - (ua+.06*1006.)*(34.-t) - m*1006.*(ts-t)
        np.testing.assert_allclose(water, 0., atol=1e-8, rtol=0)
        np.testing.assert_allclose(heat, 0., atol=.03, rtol=0)
        if ua == 450.:
            assert np.all(t[active] > 26.)
            assert np.all(q[active] >= 2800. - 3.83)
        return t, ts, x, xs, q, power

    if verification == "physics":
        with monkeypatch.context() as env:
            env.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS")
            solve(None)
        actual = solve("auto_hvac")
        if ua == 450.:
            np.testing.assert_allclose(actual[4][active], 2800., atol=.03, rtol=0)
        return

    reference = solve("sequential_hvac")
    actual = solve("auto_hvac")
    for a, b, tol in zip(actual, reference, (1e-4, 1e-4, 1e-7, 1e-7, .03, .01)):
        np.testing.assert_allclose(a, b, atol=tol, rtol=0)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("mode, target, ambient, x, cap", [
    ("HEATING", 21., 12., .006, 3900.),
    ("COOLING", 26., 34., .003, 2800.),
    ("COOLING", 26., 34., .016, 2800.),
])
@verification_cases
def test_two_rac_room_balances(dt, pressure, mode, target, ambient, x, cap, tmp_path, monkeypatch, verification):
    """Two rooms, staggered stops and a 0.03 m3/s exchange in both directions."""
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    raw = connected_two_ac_case("temperature_priority")
    raw["nodes"][0].update(t=ambient, x=[x]*6)
    ua = (450., 100.)
    schedules = [[mode]*6 for _ in ua]
    schedules[0][2] = schedules[1][4] = "OFF"
    _configure_room(raw, dt, pressure, target, x, ua[0], .15, target, schedules[0], "rh95")
    raw["nodes"][2].update(t=target, x=x, thermal_mass=240000.)
    raw["thermal_branches"][1]["conductance"] = ua[1]
    raw["aircon"][1].update(model="RAC", ac_spec=deepcopy(raw["aircon"][0]["ac_spec"]),
                            vol=.15, pre_temp=target, mode=schedules[1])
    for branch in raw["ventilation_branches"]:
        branch.pop("humidity_generation", None)
    if pressure:
        raw["nodes"][2].update(calc_p=True, p=0.)
        raw["ventilation_branches"].append({"key": "room2->outside || gap", "a": 1., "n": 1.5})

    def solve(solver, reverse=False):
        config = deepcopy(raw)
        if reverse:
            config["aircon"].reverse()
        out, art = _run(config, solver, tmp_path, monkeypatch)

        def pair(field, keys=("AC", "AC2")):
            values = np.array([read_series(art, out, field, key) for key in keys])
            assert values.shape == (2, 6) and np.isfinite(values).all()
            return values

        rooms = ("room", "room2")
        t, ts = pair("thermal_temperature", rooms), pair("thermal_temperature")
        xr, xs = pair("humidity_x", rooms), pair("humidity_x")
        m = pair("vent_mass_flow_rate", ("AC->room", "AC2->room2"))
        q = pair("aircon_sensible_heat") + pair("aircon_latent_heat")
        power = pair("aircon_power")
        on = np.array(schedules) == mode
        sign = 1. if mode == "HEATING" else -1.
        assert np.all(power[on] > 0.) and np.all(power[~on] == 0.)
        assert np.all(q[~on] == 0.) and np.all(q <= cap + .03)
        assert np.all(q[0, on[0]] >= cap - (.03 + 1. + .001*cap))
        assert np.all(sign*(target-t[0, on[0]]) > 0.)
        np.testing.assert_allclose(q, sign*m*(_h(ts, xs)-_h(t, xr)), atol=.03, rtol=0)
        if x > .01:
            assert np.max(xr-xs) > 1e-5
        # Room ledgers use signed inter-room transfer, not the reported AC load.
        heat = 240000./dt*np.diff(t, axis=1, prepend=target)
        heat -= (np.array(ua)[:, None]+.06*1006.)*(ambient-t)
        heat -= 1006.*(.036*(t[::-1]-t)+m*(ts-t))
        water = 48./dt*np.diff(xr, axis=1, prepend=x)
        water -= .06*(x-xr)+.036*(xr[::-1]-xr)+m*(xs-xr)
        np.testing.assert_allclose(heat, 0., atol=.03, rtol=0)
        np.testing.assert_allclose(water, 0., atol=1e-8, rtol=0)
        return t, ts, xr, xs, q, power

    if verification == "physics":
        with monkeypatch.context() as env:
            env.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS")
            solve(None)
        actual = solve("auto_hvac")
        reversed_units = solve("auto_hvac", reverse=True)
        for forward, backward in zip(actual, reversed_units):
            np.testing.assert_array_equal(forward, backward)
        on = np.asarray(schedules[0]) == mode
        np.testing.assert_allclose(actual[4][0, on], cap, atol=.03, rtol=0)
        return

    reference = solve("sequential_hvac")
    for reverse in (False, True):
        actual = solve("auto_hvac", reverse)
        for a, b, tol in zip(actual, reference, (1e-4, 1e-4, 1e-7, 1e-7, .03, .01)):
            np.testing.assert_allclose(a, b, atol=tol, rtol=0)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("mode,target,outside,x", [
    ("HEATING", 21., 12., .007), ("COOLING", 26., 34., .003),
])
@pytest.mark.parametrize("vent", [0., .05])
def test_room_equipment_energy(dt, mode, target, outside, x, vent, tmp_path, monkeypatch):
    """#386. Control volume around room and RAC, excluding the outdoor air."""
    raw = case("temperature_priority", count=12, x=x, outside_t=outside, moist=True)
    _configure_room(raw, dt, False, target, x, 50., .2, target, [mode]*12, "rh95")
    for branch in raw["ventilation_branches"]:
        branch["vol"] = vent
    out, art = _run(raw, None, tmp_path, monkeypatch)

    def series(field, key="AC"):
        return np.asarray(read_series(art, out, field, key), dtype=float)

    np.testing.assert_allclose(series("thermal_temperature", "room"), target, atol=1e-5, rtol=0)
    for key in ("room", "AC"):
        np.testing.assert_allclose(series("humidity_x", key), x, atol=1e-8, rtol=0)
    expected = (50. + 1.2*vent*(1006. + 1846.*x))*abs(target-outside)
    np.testing.assert_allclose(series("aircon_latent_heat"), 0., atol=1e-6, rtol=0)
    np.testing.assert_allclose(series("aircon_sensible_heat"), expected, atol=.02, rtol=0)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("ua", [125., 450.])
@pytest.mark.parametrize("mode, method, target, ambient, initial, limit", [
    ("COOLING", "rh95", 26., 34., .016, 2800.),
    ("COOLING", "coil_aoaf", 26., 34., .016, 2800.),
    ("HEATING", "rh95", 21., 12., .007, 3900.),
])
@pytest.mark.parametrize("buffer", [False, True])
def test_transient_room_equipment_energy(
        dt, ua, mode, method, target, ambient, initial, limit, buffer, tmp_path):
    """#386: check total duty from room storage and envelope independently of the coil."""
    cooling = mode == "COOLING"
    sign = 1. if cooling else -1.
    outside = np.array([.018, .018, .010, .008, .018, .018]) if cooling else np.full(6, .005)
    raw = case("temperature_priority", count=len(outside), x=initial, outside_t=ambient, moist=True)
    _configure_room(raw, dt, False, target, initial, ua, .15, target,
                    [mode] * 5 + ["OFF"], method)
    raw["nodes"][0]["x"] = outside.tolist()
    if buffer:
        raw["nodes"][1].update(moisture_capacity=24., moisture_capacity_unit="kg/(kg/kg)")
    out, art = run_from_raw(raw_config=raw, run_id="wet_room", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=buffer)

    def series(field, key="AC"):
        return np.asarray(read_series(art, out, field, key), dtype=float)

    t, x = series("thermal_temperature", "room"), series("humidity_x", "room")
    ts, xs = series("thermal_temperature"), series("humidity_x")
    m = series("vent_mass_flow_rate", "AC->room")
    latent = series("aircon_latent_heat")
    q = series("aircon_sensible_heat") + latent
    if cooling:
        assert np.max(latent) > 1. and np.all(latent >= 0.)
    else:
        np.testing.assert_allclose(latent, 0., atol=1e-6, rtol=0)
    assert np.all(q <= limit + .03) and q[-1] == 0.
    assert np.all(q[:-1] > 0.)
    if ua == 450.:
        assert np.all(sign*(t[:-1]-target) > 0.) and np.all(q[:-1] >= limit - (1.03 + .001*limit))
    else:
        # At 60 s the initial latent load alone can push this smaller
        # envelope load to the total capacity limit for one or two steps.
        saturated = 0
        if cooling and dt == 60 and not buffer:
            saturated = 2 if method == "rh95" else 1
        assert np.all(q[:saturated] >= limit - .03)
        assert np.all(t[:saturated] > target)
        np.testing.assert_allclose(t[saturated:-1], target, atol=1e-5, rtol=0)

    # 40 m³ of air and a separate sensible mass. The moisture buffer stores
    # water but has no independent thermal state in this formulation.
    h = _h(t, x)
    stored = 48.*np.diff(h, prepend=_h(target, initial))
    stored += (240000. - 48.*1006.)*np.diff(t, prepend=target)
    incoming = ua*(ambient-t) + .06*(_h(ambient, outside)-h)
    water = 48.*np.diff(x, prepend=initial)
    if buffer:
        y = series("humidity_x", "room_mx")
        water += 24.*np.diff(y, prepend=initial)
    np.testing.assert_allclose(water/dt, .06*(outside-x) + m*(xs-x), atol=1e-8, rtol=0)
    np.testing.assert_allclose(sign*q, m*(h-_h(ts, xs)), atol=.03, rtol=0)
    np.testing.assert_allclose(sign*q, incoming-stored/dt, atol=.03, rtol=0)
