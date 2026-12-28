"""Independent water and energy checks for drained room condensate."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.physics.test_humidity_balance import _raw_humidity_advection_case
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from vtsimnx.archenv.archenv import (
    saturation_vapor_pressure_pa,
    vapor_pressure_from_humidity_ratio_pa,
)


@pytest.mark.parametrize("enabled,initial", [(False, .0095), (True, .0095), (True, .005), (None, .0095)])
def test_closed_room(enabled, initial, monkeypatch, tmp_path):
    if enabled is None:
        monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    else:
        monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", str(int(enabled)))
    t, x, events = _closed_room(10., initial, tmp_path)
    if enabled is False or initial < .006:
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


@pytest.mark.parametrize("pressure,sign", [(610.435, -1), (611., 1)])
def test_condensation_near_freezing(pressure, sign, tmp_path):
    # 36 kg dry air. At 0 C the first pressure lies in the former gap.
    initial = .622 * pressure / (101325 - pressure) + 100000 * .1 / (36 * 2500800)
    t, x, events = _closed_room(-.1, initial, tmp_path)
    event, = events
    assert event["kg_s"] > 0
    assert np.all((0 < sign * t) & (sign * t < .02))
    np.testing.assert_allclose(36 * (initial - x), event["kg_s"] * 3600, atol=5e-8)
    np.testing.assert_allclose(100000 * (t + .1), event["latent_W"] * 3600, atol=.1)
    rh = 100 * vapor_pressure_from_humidity_ratio_pa(x) / saturation_vapor_pressure_pa(t)
    assert np.all((99.999 < rh) & (rh <= 100))


def _closed_room(start, initial, tmp_path):
    raw = _raw_humidity_advection_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = False
    raw["nodes"][1].update(t=start, x=initial, thermal_mass=100000.)
    raw["ventilation_branches"] = []
    raw["thermal_branches"] = []
    raw.pop("humidity_source")
    out, art = run_from_raw(raw_config=raw, run_id="closed", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    t = np.array(read_series(art, out, "thermal_temperature", "room"))
    x = np.array(read_series(art, out, "humidity_x", "room"))
    events = out["metrics"].get("room_condensation")
    return t, x, events


@pytest.mark.parametrize("dt", [60, 600, 3600])
@pytest.mark.parametrize("flow", [.005, .5])
@pytest.mark.parametrize("moist", [False, True], ids=["sensible", "enthalpy"])
def test_two_rooms_with_air_exchange(moist, dt, flow, monkeypatch, tmp_path):
    monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    raw = _raw_humidity_advection_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    raw["simulation"]["index"].update(timestep=dt, end={60: "2000-01-01T00:05:00",
                                                       600: "2000-01-01T00:50:00",
                                                       3600: "2000-01-01T05:00:00"}[dt])
    raw["nodes"] = [dict(raw["nodes"][1], key=key, t=10., x=x, thermal_mass=100000.)
                    for key, x in (("A", .0095), ("B", .0085))]
    raw["ventilation_branches"] = [
        dict(key=a + "->" + b, source=a, target=b, type="fixed_flow", vol=flow)
        for a, b in (("A", "B"), ("B", "A"))]
    raw["thermal_branches"] = []
    raw.pop("humidity_source")
    out, art = run_from_raw(raw_config=raw, run_id="pair", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    events = out["metrics"]["room_condensation"]
    assert {e["room"] for e in events} == {"A", "B"}
    t_sum, x_sum = np.zeros(6), np.zeros(6)
    vapour = np.zeros(6)
    temperatures = {}
    for room in ("A", "B"):
        t = np.array(read_series(art, out, "thermal_temperature", room))
        x = np.array(read_series(art, out, "humidity_x", room))
        assert np.all(vapor_pressure_from_humidity_ratio_pa(x) <= saturation_vapor_pressure_pa(t))
        temperatures[room] = t
        vapour += 36*x*(2500800 + 1846*t)
        t_sum += t
        x_sum += x
    water, heat = np.zeros(6), np.zeros(6)
    for e in events:
        water[e["step"] - 1] += dt * e["kg_s"]
        i = e["step"] - 1
        if moist:
            # Inter-room transfers cancel. Only liquid leaves the two rooms.
            heat[i] -= dt * e["kg_s"] * 4212.8 * temperatures[e["room"]][i]
        else:
            heat[i] += dt * e["latent_W"]
    np.testing.assert_allclose(36 * (.018 - x_sum), water.cumsum(), atol=1e-7)
    stored = 100000 * (t_sum - 20.)
    if moist:
        stored += vapour - 36 * (.0095 + .0085) * (2500800 + 1846*10.)
    np.testing.assert_allclose(stored, heat.cumsum(), atol=.2)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("origin", ["cooling", "generation"])
@pytest.mark.parametrize("moist", [False, True], ids=["sensible", "enthalpy"])
def test_condensation_from_unsaturated_initial_and_boundary_state(moist, dt, origin, monkeypatch, tmp_path):
    """Condensation must originate from cooling or generation, not imposed supersaturation."""
    from datetime import datetime, timedelta

    monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    raw = _raw_humidity_advection_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    n = 12
    raw["simulation"]["index"].update(
        length=n, timestep=dt,
        end=(datetime(2000, 1, 1) + timedelta(seconds=(n - 1) * dt)).isoformat(),
    )
    outdoor_t, outdoor_x = (10., .005) if origin == "cooling" else (20., .010)
    initial_t, initial_x = (26., .018) if origin == "cooling" else (20., .010)
    raw["nodes"][0].update(t=outdoor_t, x=outdoor_x)
    raw["nodes"][1].update(t=initial_t, x=initial_x, thermal_mass=100000.)
    raw["thermal_branches"][0]["conductance"] = 1000.
    raw["ventilation_branches"] = []
    # Closed moisture boundary. In the generation case, each step adds 25 g
    # of vapour at room temperature.
    generation = 0. if origin == "cooling" else .025 / dt
    raw["humidity_source"][0]["generation_rate"] = [generation] * n
    for temp, humidity in ((outdoor_t, outdoor_x), (initial_t, initial_x)):
        assert vapor_pressure_from_humidity_ratio_pa(humidity) < saturation_vapor_pressure_pa(temp)

    out, art = run_from_raw(raw_config=raw, run_id=origin, tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    t = np.array(read_series(art, out, "thermal_temperature", "room"))
    x = np.array(read_series(art, out, "humidity_x", "room"))
    water, heat = np.zeros(n), np.zeros(n)
    events = out["metrics"]["room_condensation"]
    assert events and all(e["room"] == "room" for e in events)
    for e in events:
        assert e["kg_s"] > 0.
        water[e["step"] - 1] += e["kg_s"]
        heat[e["step"] - 1] += e["latent_W"]

    assert np.all(vapor_pressure_from_humidity_ratio_pa(x) <= saturation_vapor_pressure_pa(t))
    # Independent backward-Euler room balances, including initial inventory.
    np.testing.assert_allclose(36 * np.diff(x, prepend=initial_x) / dt - generation + water,
                               0., atol=5e-9)
    residual = 100000 * np.diff(t, prepend=initial_t) / dt + 1000 * (t - outdoor_t)
    if moist:
        hv = 2500800 + 1846*t
        initial_vapour = initial_x * (2500800 + 1846*initial_t)
        residual += 36*np.diff(x*hv, prepend=initial_vapour)/dt
        residual += 4212.8*t*water - generation*hv
    else:
        residual -= heat
    np.testing.assert_allclose(residual, 0., atol=.02)


@pytest.mark.parametrize("flag", [None, "1", "0"])
def test_closed_moist_room_drain(monkeypatch, tmp_path, flag):
    """No external heat. Only drained liquid can change total enthalpy."""
    if flag is None:
        monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    else:
        monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", flag)
    raw = _raw_humidity_advection_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = True
    raw["nodes"][1].update(t=10., x=.0095, thermal_mass=100000.)
    raw["ventilation_branches"] = []
    raw["thermal_branches"] = []
    raw.pop("humidity_source")
    out, art = run_from_raw(raw_config=raw, run_id="enthalpy", tmp_base_dir=tmp_path,
                            add_surface=False, add_capacity=True, add_moisture_capacity=False)
    t = np.asarray(read_series(art, out, "thermal_temperature", "room"))
    x = np.asarray(read_series(art, out, "humidity_x", "room"))
    metrics = out["metrics"]
    if flag == "0":
        assert "room_condensation" not in metrics and "surface_condensation" not in metrics
        np.testing.assert_allclose(t, 10., atol=1e-5, rtol=0)
        np.testing.assert_allclose(x, .0095, atol=1e-9, rtol=0)
        return
    events = metrics["room_condensation"]
    assert events and not metrics["surface_condensation"]
    drained = np.zeros_like(x)
    for e in events:
        assert e["room"] == "room" and e["kg_s"] > 0.
        drained[e["step"] - 1] += e["kg_s"] * 3600.
    assert np.all(vapor_pressure_from_humidity_ratio_pa(x) <= saturation_vapor_pressure_pa(t))
    np.testing.assert_allclose(36.*np.diff(x, prepend=.0095), -drained, atol=1e-7, rtol=0)
    energy = 100000.*(t-10.) + 36.*(x*(2500800. + 1846.*t) - .0095*(2500800. + 18460.))
    np.testing.assert_allclose(energy, -np.cumsum(4212.8*t*drained), atol=.3, rtol=0)
