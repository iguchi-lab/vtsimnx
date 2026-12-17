"""RAC equipment enthalpy limits must not depend on pressure solving."""
from datetime import datetime, timedelta

import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("pressure", [False, True])
@pytest.mark.parametrize("solver", ["sequential_hvac", "auto_hvac"])
@pytest.mark.parametrize("mode, flow, rating, target, ambient, initial, x, guard", [
    ("HEATING", 0.05, 3900., 21., 12., 15., 0.007, 60.),
    ("HEATING", 0.10, 3900., 21., 12., 15., 0.007, 60.),
    ("COOLING", 0.05, 2800., 26., 34., 32., 0.003, 5.),
    ("COOLING", 0.15, 2800., 26., 34., 32., 0.003, 5.),
])
def test_rac_enthalpy_capacity_independent_of_pressure(
        dt, pressure, solver, mode, flow, rating, target, ambient, initial,
        x, guard, tmp_path, monkeypatch):
    # Deliberately isolate the beta coupling load definition from the
    # direct cooling/heating active constraint. Use the dry heat network and
    # dry cooling coil; the equipment enthalpy still includes vapour cp.
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "0")
    modes = [mode, mode, "OFF", mode, mode, "OFF"]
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
    raw["thermal_branches"][0]["conductance"] = 500.
    spec = make_room_ac_spec(6, "RAC")
    spec["latent_method"] = "rh95"
    raw["aircon"][0].update(model="RAC", ac_spec=spec, vol=flow,
                            pre_temp=target, mode=modes)
    out, art = run_from_raw(raw_config=raw, run_id="rac-pressure",
                            tmp_base_dir=tmp_path, add_aircon=True,
                            add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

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
    np.testing.assert_allclose(q, sign*mass*(h(supply, xs)-h(room, xr)),
                               atol=0.02, rtol=0)
    np.testing.assert_allclose(q[~active], 0., atol=1e-8, rtol=0)
    assert np.all(q[active] <= rating + 0.02)
    assert np.all(sign*(guard-supply[active]) >= -1e-5)

    # Independently compute the largest attainable equipment enthalpy load
    # from the dry room equation, setpoint, rated cap and numerical T guard.
    # The room transports dry cp; the machine transports moist enthalpy.
    storage = 240000./dt
    loss = 500. + 0.06*1006.
    g = 1.2*flow*1006.
    ratio = (1006. + 1846.*x)/1006.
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
    if flow == 0.05:
        np.testing.assert_allclose(supply[active], guard, atol=1e-4, rtol=0)
    else:
        assert np.all(q_expected[active] == rating)

    dry_advection = mass*1006.*(supply-room)
    np.testing.assert_allclose(
        storage*(room-prev)+loss*(room-ambient)-dry_advection,
        0., atol=0.03, rtol=0)
    water = 48./dt*np.diff(xr, prepend=x)-0.06*(x-xr)-mass*(xs-xr)
    np.testing.assert_allclose(water, 0., atol=5e-9, rtol=0)
