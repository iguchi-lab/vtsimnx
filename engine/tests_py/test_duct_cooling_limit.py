"""Duct cooling at finite total capacity with a separate return and supply."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


@pytest.mark.parametrize("coupled", [True, False])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("method,x,dt,maximum", [
    ("rh95", .005, 3600, None),
    ("rh95", .018, 3600, None),
    ("bf", .018, 3600, 8.),
    ("coil_aoaf", .018, 3600, None),
    ("rh95", .018, 60, None),
])
def test_duct_cooling_limit(coupled, balance, method, x, dt, maximum, tmp_path, monkeypatch):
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
    raw["simulation"]["index"].update(timestep=dt, end="2000-01-01T00:09:00" if dt == 60
                                      else "2000-01-01T09:00:00")
    raw["nodes"][0].update(t=outside, x=[x] * len(outside))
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
    rating = maximum * 1000 if maximum else 7664.646
    on = np.asarray(modes) == "COOLING"
    limited = on & (room > 27.0001)
    assert limited[1] and limited[5] and total[4] == 0.
    if outside[0] == 41:
        assert limited[0] == (x > .01)
        if x < .01:
            assert sensible[0] == pytest.approx(7338.016, abs=.01)
    assert np.all(total <= rating + .01)
    np.testing.assert_allclose(total[limited], rating, rtol=0, atol=.01)
    np.testing.assert_allclose(series("aircon_temperature_unmet")[on], room[on] - 27., rtol=0, atol=1e-4)
    if dt == 3600:
        assert room[-1] == pytest.approx(27.) and total[-1] < rating
    if x > .01:
        assert latent[limited].max() > 100.
    else:
        assert latent.max() == 0.
    # Independent room storage, equipment sensible heat and condensate balances.
    loss = 500. + 1.2 * 1006. * .02
    demand = loss * (outside - room) - 240000. / dt * np.diff(np.r_[27., room])
    np.testing.assert_allclose(sensible, demand, rtol=0, atol=.02)
    mass = (series("vent_mass_flow_rate", "return->AC") if balance == "mass"
            else 1.2 * series("vent_flow_rate", "return->AC"))
    np.testing.assert_allclose(sensible, mass * 1006. * (inlet - supply), rtol=0, atol=.01)
    removal = mass * np.maximum(0., xi - xs)
    np.testing.assert_allclose(latent, removal * (2500800. - 2366.8 * supply), rtol=0, atol=.03)
    assert np.all(vapor_pressure_from_humidity_ratio_pa(xs[on]) <= saturation_vapor_pressure_pa(supply[on]))
    assert "ductCoolingLimited=1" in (art / "solver.log").read_text()
    assert out["metrics"]["aircon_capacity_recalc"] == 0


def test_duct_cooling_retries_at_higher_speed_before_relaxing_room(tmp_path, monkeypatch):
    """Wet return following a dry start. Higher airflow alone restores feasibility."""
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_COOLING_LIMIT", "1")
    raw = fan_case(control="temperature_priority")
    raw["nodes"][0].update(t=[40.6] * 2 + [34.] * 8, x=[.018] * 10)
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
