"""Water removal, gross cooling and downstream reheat across wet and dry hours."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_room_humidity_control import case
from tests_py.test_humidistat_fan_network import fan_case
from vtsimnx.archenv.archenv import humidity_ratio_from_rh


@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("limit_kw", [20., 0.4])
def test_reheat_constraint(moist, limit_kw, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    raw = case("temperature_humidity", moist=moist, count=10)
    raw["nodes"][0]["x"] = [0.016, 0.017, 0.018, 0.016, 0.006, 0.006, 0.017, 0.018, 0.016, 0.017]
    raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"] = limit_kw
    out, art = run_from_raw(raw_config=raw, run_id="reheat", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=False, add_surface=False,
                            add_moisture_capacity=False)

    def series(field, key="AC"):
        return np.array(read_series(art, out, field, key))

    room, supply = (series("thermal_temperature", k) for k in ("room", "AC"))
    x, xs, xo = (series("humidity_x", k) for k in ("room", "AC", "outside"))
    flow = series("vent_mass_flow_rate", "AC->room")
    qs, ql, reheat = (series("aircon_" + name) for name in ("sensible_heat", "latent_heat", "reheat"))
    removal = flow * (x - xs)
    assert min(removal) >= -1e-9 and min(reheat) >= 0
    np.testing.assert_allclose(48 / 3600 * np.diff(x, prepend=0.018),
                               0.06 * (xo - x) - removal, atol=5e-9, rtol=0)
    # Reheat takes place at fixed x downstream of the cooling coil.
    if moist:
        def h(t, w):
            return 1006 * t + (2500800 + 1846 * t) * w
        np.testing.assert_allclose(qs + ql - reheat, flow * (h(room, x) - h(supply, xs)),
                                   atol=0.01, rtol=0)
    else:
        np.testing.assert_allclose(qs - reheat, flow * 1006 * (room - supply), atol=0.01, rtol=0)
        coil = supply - reheat / (flow * 1006)
        np.testing.assert_allclose(ql, removal * (2500800 - 2366.8 * coil), atol=0.01, rtol=0)
    assert ql[5] == 0 and ql[2] > 0 and reheat[2] > 0
    assert max(qs + ql) <= limit_kw * 1000 + 0.01
    if limit_kw == 0.4:
        assert series("aircon_humidity_unmet")[2] > 1.
        assert qs[2] + ql[2] > 399.99
        if moist:
            # After the dry spell, even 400 W of sensible cooling cannot
            # reach the return air dew point at this flow.
            coldest = room[7] - 400. / (flow[7] * (1006 + 1846 * x[7]))
            assert x[7] < humidity_ratio_from_rh(coldest, 100.)
            assert ql[7] < 1e-8 and series("aircon_humidity_unmet")[7] > 1.

    else:
        assert ql[7] > 0
        np.testing.assert_allclose(series("aircon_room_rh")[[2, 7]], 60., atol=0.001)
        metrics = out["metrics"]
        if moist:
            # Dry outside air removes the latent demand at steps 5 and 6.
            # With vapour storage there is no associated sensible demand.
            power = series("aircon_power")
            assert power[3] > 0 and power[6] > 0
            np.testing.assert_array_equal(power[4:6], 0.)
            np.testing.assert_array_equal(reheat[4:6], 0.)
            assert metrics["aircon_on_off_recalc"] <= 2
            assert metrics["aircon_supply_humidity_recalc"] <= 3
            assert metrics["aircon_recalc_total"] == (
                metrics["aircon_on_off_recalc"] + metrics["aircon_supply_humidity_recalc"])
        else:
            assert metrics["aircon_recalc_total"] <= 4


@pytest.mark.parametrize("method", ["rh95", "bf", "coil_aoaf"])
@pytest.mark.parametrize("verification", ("physics", "comparison"))
def test_fan_only_approach(verification, method, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    raw = fan_case(method)
    raw["simulation"]["index"].update(length=600, timestep=60, end="2000-01-01T09:59:00")
    for item in (raw["nodes"][0], raw["aircon"][0]):
        for key, value in item.items():
            if isinstance(value, list):
                item[key] = np.repeat(value, 60).tolist()
    results = []
    counts = []
    for flag in ("0", "1"):
        monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", flag)
        out, art = run_from_raw(raw_config=raw, run_id="fan" + flag, tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=False, add_surface=False,
                                add_moisture_capacity=False, log_verbosity=0)
        # A dry coil with only roundoff-sized sensible heat must consume
        # fan electricity, not the finite compressor-power limit at Q -> 0+.
        qs = np.asarray(read_series(art, out, "aircon_sensible_heat", "AC"))
        ql = np.asarray(read_series(art, out, "aircon_latent_heat", "AC"))
        flow = np.asarray(read_series(art, out, "vent_flow_rate", "return->AC"))
        mode = np.asarray(read_series(art, out, "aircon_operating_mode", "AC"))
        power = np.asarray(read_series(art, out, "aircon_power", "AC"))
        cop = np.asarray(read_series(art, out, "aircon_cop", "AC"))
        fan_only = (mode == 2) & (flow > 1e-5) & (qs + ql <= 1e-9)
        # Once the room dries, no circulation is needed to meet the setpoints.
        np.testing.assert_array_equal(power[300:360], 0.)
        spec = raw["aircon"][0]["ac_spec"]
        expected_fan_w = 1000 * spec["P_fan"]["cooling"]["rtd"] * flow / spec["V_inner"]["cooling"]["dsgn"]
        np.testing.assert_allclose(power[fan_only], expected_fan_w[fan_only], atol=1e-4, rtol=0.)
        np.testing.assert_array_equal(cop[fan_only], 0.)
        if verification == "physics":
            def series(field, key):
                return np.asarray(read_series(art, out, field, key), dtype=float)

            t = series("thermal_temperature", "room")
            x = series("humidity_x", "room")
            ts = series("thermal_temperature", "supply")
            xs = series("humidity_x", "supply")
            xr = series("humidity_x", "return")
            xo = series("humidity_x", "outside")
            # 40 m³ room and 20 m³ return plenum, 60 s step, volume balance.
            ms = 1.2 * series("vent_flow_rate", "supply->room")
            mr = 1.2 * series("vent_flow_rate", "room->return")
            assert t.shape == (600,) and np.all((25. - 1e-3 <= t) & (t <= 27. + 1e-3))
            np.testing.assert_allclose(ms, mr, atol=2e-6, rtol=0)
            np.testing.assert_allclose((500. + .024*1006.)*(27.-t) + 1006.*ms*(ts-t),
                                       0., atol=.03, rtol=0)
            np.testing.assert_allclose(.8*np.diff(x, prepend=.018), .024*(xo-x)+ms*(xs-x),
                                       atol=1e-8, rtol=0)
            np.testing.assert_allclose(.4*np.diff(xr, prepend=.018), mr*(x-xr), atol=1e-8, rtol=0)
            assert np.all(power >= 0.) and np.all(ql >= 0.)
            np.testing.assert_array_equal(power[540:], 0.)
            continue
        counts.append(out["metrics"]["aircon_recalc_total"])
        results.append([read_series(art, out, name, key) for name, key in (
            ("thermal_temperature", "room"), ("humidity_x", "room"),
            ("aircon_power", "AC"), ("aircon_latent_heat", "AC"), ("vent_flow_rate", "return->AC"))])
    if verification == "comparison":
        np.testing.assert_array_equal(results[0], results[1])
        assert counts[1] < counts[0]


@pytest.mark.parametrize("method", ["rh95", "bf", "coil_aoaf"])
def test_required_dry_circulation_power(method):
    from tests_py.test_control_consistency import _remote_return_humidity_case, run

    raw = _remote_return_humidity_case([24.6] * 3, [0.009] * 3)
    spec = raw["aircon"][0]["ac_spec"]
    raw["simulation"]["ventilation_balance"] = "volume"
    spec.update(latent_method=method, bf=0.1, bf_flow_correction=True)
    s = run(raw)
    flow = s("vent_flow_rate", "return->AC")
    assert np.all(flow > 1e-5)
    assert np.all(s("aircon_operating_mode", "AC") == 2)
    assert np.all(s("aircon_sensible_heat", "AC") + s("aircon_latent_heat", "AC") <= 1e-9)
    expected = 1000 * spec["P_fan"]["cooling"]["rtd"] * flow / spec["V_inner"]["cooling"]["dsgn"]
    np.testing.assert_allclose(s("aircon_power", "AC"), expected, atol=1e-4, rtol=0.)
    np.testing.assert_array_equal(s("aircon_cop", "AC"), 0.)
