"""Short-step cooling at the capacity boundary, including wet/dry transitions."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from vtsimnx.models.room_ac import make_room_ac_spec


@pytest.mark.parametrize("model, control, method, moist, mass, dt, solver", [
    *(("CRIEPI", "temperature_priority", "rh95", moist, True, dt, solver)
      for moist in (False, True) for dt in (60, 300, 600, 3600)
      for solver in ("newton_moist_coupled" if moist else "newton_hvac", "auto_hvac")),
    *(("CRIEPI", "temperature_priority", "rh95", False, True, dt, None)
      for dt in (60, 300, 600, 3600)),
    *(("RAC", "humidity_priority", method, False, True, 60, solver)
      for method in ("bf", "rh95", "coil_aoaf") for solver in (None, "auto_hvac")),
    *(("RAC", "temperature_priority", "rh95", True, mass, dt, "auto_hvac")
      for mass, dt in [(True, 60), (True, 300), (False, 60), (False, 300)]),
])
def test_cooling_constraint(model, control, method, moist, mass, dt, solver, tmp_path, monkeypatch):
    if solver is None:
        monkeypatch.delenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", raising=False)
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    else:
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    raw = case(control, count=10)
    n = 3600 // dt
    raw["simulation"]["index"].update(length=10*n, timestep=dt, end=f"2000-01-01T09:{60-dt//60:02d}:00")
    raw["simulation"]["calc_flag"]["p"] = True
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    weather = [26] * 10 if control == "humidity_priority" else [32, 35, 33, 29, 29, 31, 36, 36, 32, 30]
    raw["nodes"][0].update(t=np.repeat(weather, n).tolist(),
                           x=[0.018] * (3*n) + [0.006] * (3*n) + [0.018] * (4*n))
    raw["nodes"][1].update(calc_p=True, p=0.)
    if mass:
        raw["nodes"][1]["thermal_mass"] = 240000.
    raw["ventilation_branches"].append({"key": "room->outside || gap", "a": 1., "n": 1.5})
    raw["thermal_branches"][0]["conductance"] = 150.
    spec = make_room_ac_spec(6, model)
    spec["latent_method"] = method
    raw["aircon"][0].update(model=model, ac_spec=spec, vol=0.1, mode=["COOLING"] * (9*n) + ["OFF"] * n)
    out, art = run_from_raw(raw_config=raw, run_id="coil", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=mass, add_surface=False,
                            add_moisture_capacity=False)

    def series(field, key="AC"):
        return np.array(read_series(art, out, field, key))

    def h(t, x):
        return 1006*t + (2500800 + 1846*t)*x

    room, supply, outside = (series("thermal_temperature", k) for k in ("room", "AC", "outside"))
    x, xs, xo = (series("humidity_x", k) for k in ("room", "AC", "outside"))
    q = series("aircon_sensible_heat") + series("aircon_latent_heat")
    flow = series("vent_mass_flow_rate", "AC->room")
    assert len(q) == 10*n and 2790 < max(q) <= 2800.
    assert np.all(q[-n:] == 0.)
    np.testing.assert_allclose(q, flow * (h(room, x) - h(supply, xs)), atol=0.01, rtol=0)
    if model == "CRIEPI":
        power = series("aircon_power")
        assert np.all(power[q > 0.] > 0.) and np.all(power[-n:] == 0.)
        np.testing.assert_allclose(power * series("aircon_cop"), q, atol=.02, rtol=0)
        assert np.ptp(x) > .001
    # Independent storage and inflow balances, including the first step.
    water = 48/dt * np.diff(x, prepend=0.018) - 0.06*(xo-x) - flow*(xs-x)
    np.testing.assert_allclose(water, 0., atol=5e-9)
    storage = 240000/dt * np.diff(room, prepend=26.) if mass else 0.
    if moist:
        # Water is stored in either case, independently of dry heat capacity.
        vapor = (2500800 + 1846*room)*x
        storage += 48/dt * np.diff(vapor, prepend=(2500800 + 1846*26)*0.018)
        advection = 0.06*(h(outside, xo)-h(room, x)) + flow*(h(supply, xs)-h(room, x))
    else:
        advection = 1006*(0.06*(outside-room) + flow*(supply-room))
    np.testing.assert_allclose(storage + 150*(room-outside) - advection, 0., atol=0.02)
