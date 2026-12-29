"""Humidity-only starts/stops must work with actual PQ-network airflow."""
import numpy as np
import pytest

from tests_py.test_aircon_saturation import isolated_solver, run  # noqa: F401
from tests_py.physics.test_coil_latent_continuity import _raw_coil_case
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


def fan_case(method="rh95", control="humidity_priority"):
    wet_dry = [0.018] * 3 + [0.006] * 3 + [0.018] * 4
    raw = _raw_coil_case(wet_dry, duct=True)
    # 室の湿気台帳を ρ0·q で閉じる検証のため、体積収支を明示する
    raw["simulation"]["ventilation_balance"] = "volume"
    raw["simulation"]["calc_flag"]["p"] = True
    raw["nodes"][0]["t"] = 27.0
    raw["nodes"][1].update(t=27.0, x=0.018, calc_p=True, p=0.0)
    raw["thermal_branches"][0]["conductance"] = 500.0
    for branch in raw["ventilation_branches"]:
        branch["vol"] = 0.02
    raw["nodes"].extend([
        {"key": "return", "t": 27.0, "x": 0.018, "calc_t": True,
         "calc_x": True, "calc_p": True, "v": 20.0},
        {"key": "supply", "t": 27.0, "x": 0.018, "calc_t": True,
         "calc_x": True, "calc_p": True, "v": 0.0},
    ])
    ac = raw["aircon"][0]
    ac.update({"in": "return", "out": "supply", "pre_temp": 27.0, "pre_rh": 60.0,
               "control_mode": control, "max_overcooling": 2.0,
               "mode": ["COOLING"] * 9 + ["OFF"], "p_max": 440.0, "p1": 200.0,
               "q1": 0.3777777778, "q_max": 0.5222222222})
    ac.pop("vol")
    ac["ac_spec"].update(latent_method="bf" if method == "bf_fixed" else method,
                         bf=0.1, bf_flow_correction=method != "bf_fixed")
    raw["ventilation_branches"].extend([
        {"key": "supply->room", "alpha": 0.65, "area": 1.0},
        {"key": "room->return", "alpha": 0.65, "area": 1.0},
    ])
    return raw


@pytest.mark.parametrize("method", ["rh95", "bf_fixed", "bf", "coil_aoaf", "none"])
def test_wet_dry_restart_with_zero_temperature_demand(method):
    raw = fan_case(method)
    s = run(raw)
    wet = np.array([0, 1, 2, 6, 7, 8])
    rh = s("aircon_room_rh", "AC")
    qs = s("aircon_sensible_heat", "AC")
    ql = s("aircon_latent_heat", "AC")
    power = s("aircon_power", "AC")
    t = s("thermal_temperature", "room")
    flow = s("vent_flow_rate", "return->AC")
    # Outside and requested room temperatures are identical. Humidity alone
    # must start/restart cooling, with real sensible cooling and electricity.
    assert np.all(ql[wet] > 1)
    assert np.all(qs[wet] > 1)
    assert np.all(power[wet] > 0)
    assert np.max(rh[wet]) <= 60.15
    assert np.min(t[wet]) >= 25.0 - 0.001
    assert np.max(t[wet]) < 27.0
    assert np.max(flow[wet]) < 0.4  # full PQ speed delivers about 0.52 m3/s
    # After dry air removes the demand, no sensible load may keep the unit on.
    assert ql[5] == 0 and qs[5] == 0 and power[5] == 0
    assert abs(flow[5]) < 1e-4
    # Explicit OFF wins even when humidity returns.
    assert ql[9] == 0 and qs[9] == 0 and power[9] == 0
    assert abs(flow[9]) < 1e-4
    for key in ("AC", "supply"):
        outlet_rh = 100 * vapor_pressure_from_humidity_ratio_pa(s("humidity_x", key)) / \
            saturation_vapor_pressure_pa(s("thermal_temperature", key))
        assert np.max(outlet_rh) <= 100.0
    # Independent room water ledger, with both actual fan branches and fixed
    # outdoor exchange. Inventory is always the previous accepted hour.
    x = s("humidity_x", "room")
    previous = np.r_[0.018, x[:-1]]
    residual = 1.2 * 40 * (x - previous) / 3600 - 1.2 * (
        0.02 * (np.asarray(raw["nodes"][0]["x"]) - x) +
        s("vent_flow_rate", "supply->room") * s("humidity_x", "supply") -
        s("vent_flow_rate", "room->return") * x)
    assert np.max(abs(residual)) < 3e-8


def test_temperature_priority_does_not_start_for_humidity():
    s = run(fan_case(control="temperature_priority"))
    assert np.max(s("aircon_latent_heat", "AC")) == 0
    assert np.max(s("aircon_sensible_heat", "AC")) < 0.01
    assert np.max(s("aircon_power", "AC")) == 0


@pytest.mark.parametrize("method", ["rh95", "bf_fixed", "bf", "coil_aoaf", "none"])
def test_previous_airflow_does_not_override_weather_setpoint_or_off(method):
    raw = fan_case(method)
    raw["nodes"][0].update(x=[0.018] * 10, t=[27.0] * 3 + [30.0] * 4 + [27.0] * 3)
    target = np.array([27.0] * 4 + [26.0] * 6)
    raw["aircon"][0].update(pre_temp=target.tolist(), mode=["COOLING"] * 8 + ["OFF", "COOLING"])
    s = run(raw)
    active = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9])
    temperature = s("thermal_temperature", "room")
    assert np.max(temperature[active] - target[active]) < 0.01
    assert np.min(temperature[active] - target[active]) >= -2.001
    assert np.max(s("aircon_room_rh", "AC")[active]) <= 60.15
    assert np.min(s("aircon_power", "AC")[active]) > 0
    assert s("aircon_power", "AC")[8] == 0
    assert abs(s("vent_flow_rate", "return->AC")[8]) < 1e-4


@pytest.mark.parametrize("method", ["rh95", "bf_fixed", "bf", "coil_aoaf"])
def test_high_load_wet_coil_respects_rating_on_restart(method, tmp_path):
    from tests_py.physics.helpers import read_series, run_from_raw
    raw = fan_case(method, control="temperature_priority")
    raw["simulation"]["index"].update(timestep=60, end="2000-01-01T00:09:00")
    raw["nodes"][0].update(t=[36., 35., 34., 37., 35., 36., 37., 32., 35., 35.],
                           x=[0.018] * 10)
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = ["COOLING"] * 4 + ["OFF"] + ["COOLING"] * 5
    qmax = raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["rtd"] * 1000.
    out, art = run_from_raw(raw_config=raw, run_id="capacity-restart", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def s(field, key):
        return np.asarray(read_series(art, out, field, key))
    q = s("aircon_sensible_heat", "AC") + s("aircon_latent_heat", "AC")
    assert np.max(q) <= qmax + 0.002  # solver residual plus float32 serialization
    assert np.max(q) > 0.95 * qmax
    assert q[4] == 0 and s("aircon_power", "AC")[4] == 0
    assert np.max(s("aircon_temperature_unmet", "AC")) > 0


@pytest.mark.parametrize("method", ["bf", "coil_aoaf"])
def test_moist_humidistat_fixed_fan(method, tmp_path):
    from tests_py.physics.helpers import read_series, run_from_raw
    raw = fan_case(method)
    raw["nodes"][1]["calc_p"] = False  # Pressure reference for the recirculation loop.
    raw["nodes"][2]["v"] = 0.
    raw["simulation"]["ventilation_balance"] = "mass"
    raw["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
    out, art = run_from_raw(raw_config=raw, run_id="wet-fan", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)
    log = (art / "solver.log").read_text()
    assert "newton_moist_coupled accepted=1 duct=0" in log
    latent = np.asarray(read_series(art, out, "aircon_latent_heat", "AC"))
    assert np.all(latent[[0, 1, 2, 6, 7, 8]] > 1)
    assert latent[5] == latent[9] == 0


def test_wet_dry_crossing_at_same_flow():
    """A dry mixing solve used to jump straight back to a wet boundary."""
    raw = fan_case("coil_aoaf")
    raw["nodes"][1]["calc_p"] = False
    raw["nodes"][2]["v"] = 0.
    raw["aircon"][0]["ac_spec"]["min_process"] = {"cooling": 2.7, "heating": 2.7}
    raw["heat_source"] = [{"room": "room", "generation_rate": [62.] * 10,
                           "convection": 1., "radiation": 0.}]
    raw["humidity_source"] = [{"room": "room", "generation_rate": [44 / 2550000] * 10}]
    result = run(raw)
    latent = result("aircon_latent_heat", "AC")
    assert np.all(np.isfinite(latent))
    assert latent[6] > 0.
    assert latent[9] == 0.


@pytest.mark.parametrize("method", ["bf", "coil_aoaf"])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("reference", [False, True])
def test_isolated_return_preserves_vapour_inventory(method, balance, reference):
    """Stopping circulation isolates a 20 m3 return with no dry heat capacity."""
    raw = fan_case(method)
    raw["nodes"][1]["calc_p"] = not reference
    raw["simulation"]["ventilation_balance"] = balance
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = True
    result = run(raw)
    flow = result("vent_flow_rate", "return->AC")
    stopped = [3, 4, 5, 9]
    assert np.all(flow[stopped] == 0.)
    assert np.all(flow[[2, 6, 8]] > 0.)
    for field, atol in (("thermal_temperature", 2e-5), ("humidity_x", 1e-8)):
        state = result(field, "return")
        np.testing.assert_allclose(state[stopped], state[[2, 2, 2, 8]], rtol=0, atol=atol)


@pytest.mark.parametrize("method", ["bf", "coil_aoaf"])
@pytest.mark.parametrize("floor", [12., 18.])
def test_moist_duct_room_target_respects_coil_floor(method, floor):
    """A warmer minimum coil temperature can leave a real humidity deficit."""
    raw = fan_case(method)
    raw["nodes"][1]["calc_p"] = False
    raw["nodes"][2]["v"] = 0.
    raw["simulation"]["ventilation_balance"] = "mass"
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = True
    raw["aircon"][0]["min_coil_temperature"] = floor
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    s = run(raw)
    active = s("aircon_latent_heat", "AC") > 0.
    assert active[0] and active[6] and not active[9]
    assert np.min(s("thermal_temperature", "AC")[active]) >= floor - 0.001
    assert np.min(s("thermal_temperature", "room")[active]) >= 25. - 0.001
    rh = s("aircon_room_rh", "AC")[0]
    if floor == 12.:
        assert abs(rh - 60.) <= 0.15
    else:
        assert rh > 60.15
    assert s("aircon_power", "AC")[9] == 0.
