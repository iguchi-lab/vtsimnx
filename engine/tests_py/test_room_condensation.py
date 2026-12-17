"""Independent inventory and sensible heat checks for drained room condensate."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.physics.test_humidity_balance import _raw_humidity_advection_case
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from vtsimnx.archenv.archenv import (
    saturation_vapor_pressure_pa,
    vapor_pressure_from_humidity_ratio_pa,
)


@pytest.mark.parametrize("enabled,initial", [(False, .0095), (True, .0095), (True, .005)])
def test_closed_room(enabled, initial, monkeypatch, tmp_path):
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", str(int(enabled)))
    raw = _raw_humidity_advection_case()
    raw["nodes"][1].update(t=10., x=initial, thermal_mass=100000.)
    raw["ventilation_branches"] = []
    raw["thermal_branches"] = []
    raw.pop("humidity_source")
    out, art = run_from_raw(raw_config=raw, run_id="closed", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    t = np.array(read_series(art, out, "thermal_temperature", "room"))
    x = np.array(read_series(art, out, "humidity_x", "room"))
    events = out["metrics"].get("room_condensation")
    if not enabled or initial < .006:
        assert events == ([] if enabled else None)
        np.testing.assert_allclose(t, 10.)
        np.testing.assert_allclose(x, initial)
        return
    event, = events
    assert event["room"] == "room" and event["step"] == 1
    assert event["kg_s"] > 0
    np.testing.assert_allclose(36 * (initial - x), event["kg_s"] * 3600, atol=5e-8)
    np.testing.assert_allclose(100000 * (t - 10.), event["latent_W"] * 3600, atol=.1)
    np.testing.assert_allclose(event["latent_W"], event["kg_s"] * (2500800 - 2366.8 * t))
    for temp, humidity in zip(t, x):
        rh = 100 * vapor_pressure_from_humidity_ratio_pa(humidity) / saturation_vapor_pressure_pa(temp)
        assert 99.999 < rh <= 100


@pytest.mark.parametrize("dt", [60, 600, 3600])
def test_two_rooms_with_air_exchange(dt, monkeypatch, tmp_path):
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    raw = _raw_humidity_advection_case()
    raw["simulation"]["index"].update(timestep=dt, end={60: "2000-01-01T00:05:00",
                                                       600: "2000-01-01T00:50:00",
                                                       3600: "2000-01-01T05:00:00"}[dt])
    raw["nodes"] = [dict(raw["nodes"][1], key=key, t=10., x=x, thermal_mass=100000.)
                    for key, x in (("A", .0095), ("B", .0085))]
    raw["ventilation_branches"] = [
        dict(key=a + "->" + b, source=a, target=b, type="fixed_flow", vol=.005)
        for a, b in (("A", "B"), ("B", "A"))]
    raw["thermal_branches"] = []
    raw.pop("humidity_source")
    out, art = run_from_raw(raw_config=raw, run_id="pair", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    events = out["metrics"]["room_condensation"]
    assert {e["room"] for e in events} == {"A", "B"}
    t_sum, x_sum = np.zeros(6), np.zeros(6)
    for room in ("A", "B"):
        t = np.array(read_series(art, out, "thermal_temperature", room))
        x = np.array(read_series(art, out, "humidity_x", room))
        assert np.all(vapor_pressure_from_humidity_ratio_pa(x) <= saturation_vapor_pressure_pa(t))
        t_sum += t
        x_sum += x
    water, heat = np.zeros(6), np.zeros(6)
    for e in events:
        water[e["step"] - 1] += dt * e["kg_s"]
        heat[e["step"] - 1] += dt * e["latent_W"]
    np.testing.assert_allclose(36 * (.018 - x_sum), water.cumsum(), atol=1e-7)
    np.testing.assert_allclose(100000 * (t_sum - 20.), heat.cumsum(), atol=.2)
