"""Temperature-priority cooling with a recirculating duct and fan curve."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case
from vtsimnx.archenv.archenv import humidity_ratio_from_rh


def solve(method, dt, enabled, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_COIL_MOISTURE", str(int(enabled)))
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    for flag in ("HVAC_CONSTRAINTS", "DUCT_NEWTON", "DUCT_HEATING_LIMIT", "DUCT_COOLING_LIMIT", "DUCT_MIN_SPEED"):
        monkeypatch.setenv("VTSIMNX_BETA_" + flag, "1")
    raw = fan_case(method, control="temperature_priority")
    raw["simulation"]["index"].update(timestep=dt, end="2000-01-01T00:09:00" if dt == 60
                                      else "2000-01-01T09:00:00")
    raw["nodes"][0].update(t=[36., 35., 34., 37., 35., 36., 37., 32., 35., 35.], x=[.018] * 10)
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    raw["aircon"][0]["mode"] = ["COOLING"] * 4 + ["OFF"] + ["COOLING"] * 5
    out, art = run_from_raw(raw_config=raw, run_id=f"coil_{enabled}", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False, add_moisture_capacity=False)

    def series(name, key="AC"):
        return np.asarray(read_series(art, out, name, key), dtype=float)

    return out["metrics"]["aircon_supply_humidity_recalc"], np.stack([
        series("thermal_temperature"), series("thermal_temperature", "return"),
        series("humidity_x"), series("humidity_x", "return"),
        series("aircon_latent_heat"), series("vent_flow_rate", "return->AC")])


@pytest.mark.parametrize("method", ["rh95", "bf_fixed", "bf", "coil_aoaf"])
@pytest.mark.parametrize("dt", [60, 3600])
def test_wet_coil(method, dt, tmp_path, monkeypatch):
    before, ref = solve(method, dt, False, tmp_path, monkeypatch)
    after, data = solve(method, dt, True, tmp_path, monkeypatch)
    assert after < before
    np.testing.assert_allclose(data[:2], ref[:2], atol=1e-4, rtol=0)
    np.testing.assert_allclose(data[2:4], ref[2:4], atol=2e-8, rtol=0)
    np.testing.assert_allclose(data[4], ref[4], atol=.02, rtol=0)
    assert data[4, 4] == 0
    t, ti, x, xi, latent, flow = np.delete(data, 4, axis=1)
    assert np.all(latent > 0)
    mass = 1.2 * flow
    lv = 2500800 - 2366.8 * t
    # The coil law uses lv for evaporation. The reported latent part
    # complements the mean-cp sensible term in the enthalpy difference.
    np.testing.assert_allclose(latent, mass * (xi - x) * (2500800 + 923*(ti + t)),
                               atol=.01, rtol=0)
    saturation = humidity_ratio_from_rh(t, 100.)
    if method == "rh95":
        expected = humidity_ratio_from_rh(t, 95.)
    elif method.startswith("bf"):
        bf = .1 if method == "bf_fixed" else .1 ** (.457554 / flow)
        surface = ti - (ti - t) / (1 - bf)
        expected = bf * xi + (1 - bf) * humidity_ratio_from_rh(surface, 100.)
    else:
        kx = .037 * np.log(flow / .133) + .0637
        xs = (xi + np.minimum(xi, saturation)) / 2
        surface = (ti + t) / 2 - mass * 1006 * (ti - t) / (kx * (1006 + 1846 * xs) * 4.84)
        hr = (2500800 + 1846 * surface) * kx * (xs - humidity_ratio_from_rh(surface, 100.)) * 4.84
        expected = xi - hr / (mass * lv)
    np.testing.assert_allclose(x, np.clip(expected, 0, saturation), atol=3e-8, rtol=0)
