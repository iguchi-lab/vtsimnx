"""RAC equipment enthalpy limits must not depend on pressure solving."""
from copy import deepcopy
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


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
def test_rac_enthalpy_capacity_independent_of_pressure(
        dt, pressure, mode, flow, rating, target, ambient, initial,
        x, guard, tmp_path, monkeypatch):
    # Deliberately isolate the beta coupling load definition from the
    # direct cooling/heating active constraint. Use the dry heat network and
    # dry cooling coil; the equipment enthalpy still includes vapour cp.
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    partial = initial == target
    modes = [mode] * 5 + ["OFF"] if partial else [mode, mode, "OFF", mode, mode, "OFF"]
    raw = case("temperature_priority", count=len(modes), x=x,
               outside_t=ambient, moist=False)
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
    conductance = 50. if partial else 500.
    raw["thermal_branches"][0]["conductance"] = conductance
    spec = make_room_ac_spec(6, "RAC")
    spec["latent_method"] = "rh95"
    raw["aircon"][0].update(model="RAC", ac_spec=spec, vol=flow,
                            pre_temp=target, mode=modes)

    def solve(solver):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=solver,
                            tmp_base_dir=tmp_path, add_aircon=True,
                            add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

        if solver == "auto_hvac":
            stats = out["metrics"]["auto_hvac"]
            assert stats["steps"] == len(modes)
            assert stats["sequential"] + stats["newton_selected"] == len(modes)
            assert stats["newton_attempted"] == stats["newton_accepted"] + stats["fallback"]
            if not pressure:
                assert stats["sequential"] == len(modes)
            elif partial:
                assert stats["by_state"]["single"]["accepted"] > 0, stats
        return _check_room(out, art, modes, mode, x, flow, rating, target, ambient,
                           initial, guard, dt, conductance, partial, solver != "0")

    # Both paths use the same equipment enthalpy definition. Mode 0 does not.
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
                initial, guard, dt, conductance, partial, enthalpy):
    def series(field, key="AC"):
        return np.asarray(read_series(art, out, field, key))

    def h(t, humidity):
        return 1006*t + (2500800 + 1846*t)*humidity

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
    lift = h(supply, xs)-h(room, xr) if enthalpy else 1006.*(supply-room)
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
