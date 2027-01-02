"""Coupled heating limits, coordinated stops, and independent room balances."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import connected_two_ac_case
from vtsimnx.models.room_ac import make_room_ac_spec


@pytest.mark.parametrize("mode", ["auto_hvac", "sequential_hvac", "newton_hvac"])
def test_two_room_heating_limits(mode, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
    raw = connected_two_ac_case("temperature_priority", count=10)
    ambient = np.array([-1.3, -4., 5., 10., 18., 25., 2., -6., -2., 15.])
    raw["nodes"][0].update(t=ambient.tolist(), x=[0.003] * 10)
    for node in raw["nodes"][1:]:
        node.update(t=20., x=0.005, thermal_mass=240000.)
    ua = [150., 110.]
    for i, ac in enumerate(raw["aircon"]):
        raw["thermal_branches"][i]["conductance"] = ua[i]
        spec = make_room_ac_spec(6, "CRIEPI")
        spec["latent_method"] = "rh95"
        ac.update(model="CRIEPI", ac_spec=spec, vol=0.1, pre_temp=21., mode=["HEATING"] * 10)
    raw["aircon"][0]["mode"][3] = "OFF"
    raw["aircon"][1]["mode"][7] = "OFF"

    def solve(name):
        out, art = run_from_raw(raw_config=raw, run_id=name, tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=True, add_surface=False,
                                add_moisture_capacity=False)
        assert out["metrics"]["aircon_recalc_total"] <= 2
        return np.array([read_series(art, out, field, key) for field, keys in (
            ("thermal_temperature", ("room", "room2")), ("aircon_sensible_heat", ("AC", "AC2")),
            ("humidity_x", ("room", "room2")), ("aircon_power", ("AC", "AC2"))) for key in keys])

    results = solve("forward")
    raw["aircon"].reverse()
    np.testing.assert_array_equal(solve("reversed"), results)
    temperature, heat = results[:2], results[2:4]
    humidity = results[4:6]
    ratio = 1. + 1846. * humidity / 1006.
    # With both rooms held at 21 C only the first unit would overload.
    # Its shortfall cools the neighbouring room, activating the second limit.
    storage = 240000. / 3600
    loss = np.array(ua) + 1.2 * 1006 * 0.05
    initial = storage * (21. - 20.) + loss * (21. - ambient[0])
    initial *= ratio[:, 0]
    assert initial[0] > 3900. > initial[1]
    # The comparison executable reserves 0.01 W. The coupled row binds at the rating.
    limit = 3899.99 if mode == "sequential_hvac" else 3900.
    np.testing.assert_allclose(heat[:, 0], limit, atol=0.001, rtol=0)
    assert np.all(heat[:, 0] <= 3900.)
    assert heat[0, 3] == heat[1, 7] == 0.
    assert np.all(heat[:, 5] == 0.) and np.all(heat[:, 6] > 0.)
    assert np.all((heat >= 0.) & (heat <= 3900.001))
    for i in range(2):
        t = temperature[i]
        balance = storage * np.diff(t, prepend=20.) + loss[i] * (t - ambient)
        balance += 1.2 * 1006 * 0.03 * (t - temperature[1 - i])
        np.testing.assert_allclose(heat[i], balance * ratio[i], atol=0.001, rtol=0)
        np.testing.assert_allclose(t[(heat[i] > 0.) & (heat[i] < 3899.989)], 21., atol=1e-5)


@pytest.mark.parametrize("control", ["humidity_priority", "temperature_humidity"])
def test_other_humidistat_during_restart(control, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    raw = connected_two_ac_case(control)
    raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"] = 1.
    raw["aircon"][1]["min_coil_temperature"] = 0.
    raw["aircon"][0]["mode"] = ["COOLING", "OFF", "COOLING", "OFF", "COOLING", "COOLING"]
    values = []
    for name in ("forward", "reversed"):
        out, art = run_from_raw(raw_config=raw, run_id=name, tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=False, add_surface=False,
                                add_moisture_capacity=False)
        values.append(np.array([read_series(art, out, "aircon_" + field, key)
                                for field in ("sensible_heat", "latent_heat", "reheat", "room_rh")
                                for key in ("AC", "AC2")]).reshape(4, 2, -1))
        raw["aircon"].reverse()
    np.testing.assert_allclose(values[0], values[1], rtol=0, atol=1e-4)
    qs, ql, reheat, rh = values[0]
    np.testing.assert_allclose(rh[1], 58., atol=0.05, rtol=0)
    assert np.all((qs[0] + ql[0] + reheat[0])[[1, 3]] == 0.)
    assert np.all((qs[0] + ql[0])[[0, 2, 4, 5]] > 0.)
    assert max(qs[0] + ql[0]) <= 1002.01
