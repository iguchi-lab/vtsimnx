"""Acceptance is both physically balanced and consistent with control intent."""
import numpy as np
import pytest

from app.builder import build_config
from app.builder.validate import ValidationError
import app.solver_runner as sr
from tests_py.test_aircon_saturation import isolated_solver, run  # noqa: F401
from tests_py.physics.test_coil_latent_continuity import _raw_coil_case


def cooling_case(model="RAC", limit=7.0):
    raw = _raw_coil_case([0.018] * 3, duct=True)
    raw["aircon"][0]["model"] = model
    raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"] = limit
    return raw


@pytest.mark.parametrize("model", ["RAC", "DUCT_CENTRAL"])
def test_capacity_search_retains_a_feasible_requested_temperature(model):
    reference = run(cooling_case(model, 20.0))
    assert max(reference("aircon_sensible_heat", "AC") +
               reference("aircon_latent_heat", "AC")) < 7000
    limited = run(cooling_case(model, 7.0))
    np.testing.assert_allclose(limited("thermal_temperature", "room"), 27.5, atol=0.002)
    assert max(limited("aircon_sensible_heat", "AC") +
               limited("aircon_latent_heat", "AC")) <= 7008


def test_true_capacity_shortfall_remains_bounded():
    s = run(cooling_case(limit=4.0))
    assert min(s("thermal_temperature", "room")) > 27.5
    assert max(s("aircon_sensible_heat", "AC") + s("aircon_latent_heat", "AC")) <= 4005


@pytest.mark.parametrize("field,value", [
    ("latent_method", "misspelled"), ("bf", -0.1), ("bf", 1.0), ("bf", 0.995),
    ("Af", -0.3), ("Ao", 0.0),
    ("bf_reference_flow_rate", 0.0), ("bf_reference_flow_rate", -0.2),
    ("bf_flow_correction", "yes"),
])
def test_explicit_invalid_latent_inputs_are_rejected(field, value):
    raw = cooling_case()
    raw["aircon"][0]["ac_spec"][field] = value
    with pytest.raises((ValidationError, ValueError)):
        build_config(raw, output_path=None, add_surface=False, add_capacity=False)


def test_rh100_is_an_explicit_alias_for_saturation_only():
    raw = cooling_case()
    raw["aircon"][0]["ac_spec"]["latent_method"] = "none"
    a = run(raw)
    raw["aircon"][0]["ac_spec"]["latent_method"] = "rh100"
    b = run(raw)
    for field in ("humidity_x", "aircon_sensible_heat", "aircon_latent_heat", "aircon_power"):
        np.testing.assert_array_equal(a(field, "AC"), b(field, "AC"))


def test_missing_duct_spec_rejected_before_solve():
    raw = cooling_case("DUCT_CENTRAL")
    del raw["aircon"][0]["ac_spec"]["P_fan"]
    with pytest.raises((ValidationError, ValueError), match="P_fan"):
        build_config(raw, output_path=None, add_surface=False, add_capacity=False)


def test_direct_solver_does_not_turn_missing_power_spec_into_zero_success():
    built = build_config(cooling_case("DUCT_CENTRAL"), output_path=None,
                         add_surface=False, add_capacity=False)
    ac = next(n for n in built["nodes"] if n["type"] == "aircon")
    del ac["ac_spec"]["P_fan"]
    result = sr.run_solver(built)
    assert result["status"] == "error", result


@pytest.mark.parametrize("mode", ["temperature_humidity"])
def test_unsupported_humidistat_coil_combination_is_not_silently_ignored(mode):
    raw = cooling_case()
    raw["aircon"][0].update(control_mode=mode, pre_rh=60.0)
    with pytest.raises((ValidationError, ValueError), match="latent_method"):
        build_config(raw, output_path=None, add_surface=False, add_capacity=False)


def test_temperature_priority_rejects_ideal_coil():
    raw = cooling_case()
    raw["aircon"][0].update(control_mode="temperature_priority")
    raw["aircon"][0]["ac_spec"]["latent_method"] = "ideal_coil"
    with pytest.raises((ValidationError, ValueError), match="latent_method"):
        build_config(raw, output_path=None, add_surface=False, add_capacity=False)


def test_ideal_room_load_ignores_latent_method():
    raw = cooling_case()
    raw["simulation"]["calc_flag"]["x"] = True
    raw["nodes"][1]["calc_x"] = True
    raw["aircon"][0].update(control_mode="ideal_room_load", pre_rh=50.0)
    raw["aircon"][0]["ac_spec"]["latent_method"] = "rh95"
    build_config(raw, output_path=None, add_surface=False, add_capacity=False)


def fan_case(off_flow, initial_outdoor=32.0):
    raw = cooling_case("DUCT_CENTRAL", 20.0)
    raw["nodes"][0]["t"] = [initial_outdoor, 24.0, 24.0]
    raw["nodes"][1].update(calc_p=True, p=0.0)
    raw["simulation"]["calc_flag"]["p"] = True
    ac = raw["aircon"][0]
    ac.pop("vol")
    ac.update(p_max=440.0, p1=200.0, q1=0.3777777778, q_max=0.5222222222,
              mode=["COOLING", "OFF", "OFF"], vol_zero=off_flow)
    return raw


@pytest.mark.parametrize("off_flow", [0.0, 0.04])
def test_stopped_compressor_has_explicit_fan_state_and_power(off_flow):
    a = run(fan_case(off_flow))
    b = run(fan_case(off_flow, 30.0))
    for s in (a, b):
        assert max(s("aircon_sensible_heat", "AC")[1:]) == 0
        assert max(s("aircon_latent_heat", "AC")[1:]) == 0
        flow = s("vent_flow_rate", "room->AC")[1:]
        power = s("aircon_power", "AC")[1:]
        if off_flow == 0:
            assert max(abs(flow)) < 1e-4
            assert max(power) == 0
        else:
            assert min(flow) > 0.01
            assert min(power) > 1.0
    np.testing.assert_allclose(a("vent_flow_rate", "room->AC")[1:],
                               b("vent_flow_rate", "room->AC")[1:], atol=1e-4)


def test_ideal_cooling_still_accounts_for_explicit_reheat():
    from tests_py.test_room_humidity_control import case
    raw = case()
    raw["aircon"][0].update(model="IDEAL", reheat_cop=2.0)
    s = run(raw)
    assert min(s("aircon_reheat", "AC")) > 0
    np.testing.assert_allclose(s("aircon_power", "AC"), s("aircon_reheat", "AC") / 2)


def test_heating_only_off_ventilation_uses_heating_fan_spec():
    from tests_py.test_heating_fan_coupling import heating_fan_case
    raw = heating_fan_case(restart=True)
    raw["aircon"][0]["vol_zero"] = 0.04
    s = run(raw)
    assert s("aircon_sensible_heat", "AC")[1] == 0
    assert s("aircon_power", "AC")[1] > 1
    assert s("vent_flow_rate", "room->AC")[1] > 0.01


def test_thermostat_stop_does_not_keep_a_rejected_supply_state():
    from tests_py.test_heating_fan_coupling import heating_fan_case
    raw = heating_fan_case()
    raw["simulation"]["calc_flag"]["x"] = True
    raw["nodes"][0].update(t=[19.0, 21.0], x=0.005)
    raw["nodes"][1].update(calc_x=True, x=0.005, v=30.0)
    s = run(raw)
    assert s("aircon_sensible_heat", "AC")[0] > 1
    assert s("aircon_sensible_heat", "AC")[1] == 0
    assert abs(s("vent_flow_rate", "room->AC")[1]) < 1e-10
    for field in ("thermal_temperature", "humidity_x"):
        assert s(field, "AC")[1] == pytest.approx(s(field, "AC")[0], abs=1e-7)


@pytest.mark.parametrize("control", ["humidity_priority", "temperature_humidity"])
def test_cooling_humidistat_does_not_disable_heating_airflow_recovery(control):
    from tests_py.test_heating_fan_coupling import heating_fan_case
    raw = heating_fan_case()
    raw["simulation"]["calc_flag"]["x"] = True
    raw["nodes"][0]["x"] = 0.005
    raw["nodes"][1].update(calc_x=True, x=0.005, v=30.0)
    raw["aircon"][0].update(control_mode=control, pre_rh=60.0)
    s = run(raw)
    assert s("thermal_temperature", "room")[-1] == pytest.approx(20.0, abs=1e-3)
    assert 20.0 < s("thermal_temperature", "AC")[-1] < 60.0
    # The room balance uses fixed dry cp. With humidity enabled the duct
    # reports the enthalpy rise at unchanged x, including water vapour.
    room = s("thermal_temperature", "room")[-1]
    supply = s("thermal_temperature", "AC")[-1]
    mass = 1.2 * s("vent_flow_rate", "room->AC")[-1]
    assert mass * 1006.0 * (supply - room) == pytest.approx(7000.0, abs=2.0)
    coil = 7000.0 * (1.0 + 1846.0 * 0.005 / 1006.0)
    assert s("aircon_sensible_heat", "AC")[-1] == pytest.approx(coil, abs=2.0)
    assert s("aircon_latent_heat", "AC")[-1] == pytest.approx(0.0, abs=2.0)


def _remote_return_humidity_case(temperatures, humidity):
    from tests_py.test_room_humidity_control import case
    raw = case("humidity_priority", outside_t=26.0, count=len(temperatures))
    raw["nodes"].append({"key": "return", "t": temperatures, "x": humidity, "p": 0.0})
    raw["simulation"]["calc_flag"]["p"] = True
    raw["nodes"][1]["calc_p"] = True
    raw["ventilation_branches"].append({"key": "room->return", "alpha": 0.65, "area": 2.0})
    raw["thermal_branches"][0]["conductance"] = 100.0
    raw["aircon"][0].pop("vol")
    raw["aircon"][0].update({"model": "DUCT_CENTRAL", "in": "return", "out": "room",
                             "p_max": 440.0, "p1": 200.0, "q1": 0.3777777778, "q_max": 0.5222222222})
    raw["aircon"][0]["ac_spec"]["V_inner"]["cooling"]["dsgn"] = 0.1
    return raw


def test_humidity_priority_does_not_cycle_when_fan_mixing_requires_heating_at_floor():
    raw = _remote_return_humidity_case([20.0, 20.0, 27.0], [0.014, 0.014, 0.020])
    s = run(raw)
    assert min(s("thermal_temperature", "room")) >= 24.0 - 0.001
    assert min(s("aircon_humidity_unmet", "AC")[:2]) > 0
    assert max(s("aircon_power", "AC")[:2]) == 0
    assert max(s("aircon_reheat", "AC")) == 0
    assert s("aircon_latent_heat", "AC")[-1] > 1  # Lockout ends at the next timestep.


@pytest.mark.parametrize("return_x", [0.009, 0.01115])
def test_humidity_priority_can_meet_demand_by_dry_return_air_without_heating(return_x):
    # The second case is near the RH limit: premature cooling raises RH and
    # would incorrectly select the overcooling floor instead of fan-only flow.
    raw = _remote_return_humidity_case([24.8] * 3, [return_x] * 3)
    s = run(raw)
    assert min(s("thermal_temperature", "room")) >= 24.0 - 0.001
    assert max(s("thermal_temperature", "room")) < 26.0 - 0.01
    assert max(s("thermal_temperature", "AC")) <= 24.8 + 0.001
    assert max(s("aircon_room_rh", "AC")) <= 60.05
    assert max(s("aircon_sensible_heat", "AC")) < 1.0
    assert max(s("aircon_latent_heat", "AC")) < 1.0
    assert max(s("aircon_reheat", "AC")) == 0
    assert min(s("aircon_power", "AC")) > 1.0  # Intentional fan-only operation.
    assert max(s("aircon_cop", "AC")) == 0.0  # No compressor on the dry-mixing root.


@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("return_t,fan_only", [(24.8, True), (27.0, False)])
def test_temperature_started_humidistat_resolves_cold_return_or_real_cooling(moist, return_t, fan_only):
    # The off room is warmer than the target, but the duct's remote return
    # can be colder than it. Neither an ON/OFF cycle nor fictitious coil
    # heating is a valid solution. A warm return must still use the compressor.
    raw = _remote_return_humidity_case([return_t] * 3, [0.009] * 3)
    raw["nodes"][0].update(t=26.3, x=[0.009] * 3)
    raw["nodes"][1]["x"] = 0.009
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    s = run(raw)
    assert min(s("thermal_temperature", "room")) >= 24.0 - 0.001
    assert max(s("thermal_temperature", "room")) <= 26.001
    assert max(s("aircon_room_rh", "AC")) < 60.0
    # A dry coil has no water removal, including on the enthalpy basis.
    assert max(abs(s("aircon_latent_heat", "AC"))) == 0.0
    assert max(s("thermal_temperature", "AC")) <= return_t + 0.001
    assert max(s("aircon_reheat", "AC")) == 0.0
    assert min(s("aircon_power", "AC")) > 1.0
    if fan_only:
        # A rejected OFF trial must preserve the lower current-load fan candidate.
        design = raw["aircon"][0]["ac_spec"]["V_inner"]["cooling"]["dsgn"]
        assert max(s("vent_flow_rate", "return->AC")) < design
        assert max(s("aircon_sensible_heat", "AC")) < 1.0
        assert max(s("aircon_cop", "AC")) == 0.0
    else:
        assert min(s("aircon_sensible_heat", "AC")) > 1.0
        assert min(s("aircon_cop", "AC")) > 0.0


@pytest.mark.parametrize("moist", [False, True])
def test_humidity_airflow_rechecks_capacity_and_coil_direction(moist):
    # The first hour is capacity limited. The next hours have a colder return
    # and a much smaller load: yesterday's unmet room temperature is not a
    # capacity constraint and cannot authorize heating in cooling mode.
    raw = _remote_return_humidity_case([27.0, 24.8, 24.8], [0.009] * 3)
    raw["nodes"][0].update(t=[46.0, 26.3, 26.3], x=[0.009] * 3)
    raw["nodes"][1]["x"] = 0.009
    raw["aircon"][0]["ac_spec"]["Q"]["cooling"]["max"] = 0.5
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    s = run(raw)
    assert s("aircon_temperature_unmet", "AC")[0] > 0.1
    active = s("aircon_operating_mode", "AC") == 2
    assert np.all(s("thermal_temperature", "AC")[active] <=
                  np.array([27.0, 24.8, 24.8])[active] + 0.001)
    assert max(s("aircon_reheat", "AC")) == 0.0
    assert max(s("aircon_sensible_heat", "AC") + s("aircon_latent_heat", "AC")) <= 500.01


@pytest.mark.parametrize("method", ["bf", "coil_aoaf"])
def test_humidity_priority_duct_wet_coil_conserves_exported_water_and_heat(method):
    raw = _remote_return_humidity_case([27.0] * 3, [0.018] * 3)
    raw["nodes"][-1].update(calc_x=True, v=30.0, x=0.018)
    ac = raw["aircon"][0]
    ac["ac_spec"]["V_inner"]["cooling"]["dsgn"] = 0.5
    ac["ac_spec"]["latent_method"] = method
    if method == "coil_aoaf":
        ac["ac_spec"]["Ao"] = 2.0
    s = run(raw)
    mass = abs(s("vent_mass_flow_rate", "return->AC"))
    x_in, x_out = s("humidity_x", "return"), s("humidity_x", "AC")
    t_out = s("thermal_temperature", "AC")
    latent = mass * np.maximum(0, x_in-x_out) * (2500800.0-2366.8*t_out)
    actual = s("aircon_latent_heat", "AC")
    active = s("aircon_operating_mode", "AC") == 2
    assert max(actual) > 1.0
    assert max(abs(latent[active]-actual[active])) <= 0.1


@pytest.mark.parametrize("moist", [False, True])
def test_dry_mixing_keeps_only_necessary_fan_hours(moist):
    # With humid outdoor air, the dry return alone meets the target.
    # The same command becomes unnecessary when outdoor air dries out.
    raw = _remote_return_humidity_case([24.8] * 6, [0.009] * 6)
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    raw["nodes"][0].update(x=[0.018, 0.018, 0.007, 0.007, 0.018, 0.018],
                           t=[26., 26., 25.5, 25.5, 26., 26.])
    s = run(raw)
    fan = np.array([True, True, False, False, True, True])
    power = s("aircon_power", "AC")
    assert np.all(power[fan] > 0)
    assert np.all(power[~fan] == 0)
    assert np.all(s("aircon_cop", "AC") == 0)
    assert np.all(s("aircon_latent_heat", "AC") == 0)
    assert np.all(s("aircon_reheat", "AC") == 0)
    assert np.max(s("aircon_room_rh", "AC")) <= 60.1
    np.testing.assert_allclose(s("thermal_temperature", "AC")[fan], 24.8, atol=1e-4, rtol=0)


@pytest.mark.parametrize("moist", [False, True])
def test_humidity_airflow_uses_current_load_independently_of_previous_speed(moist):
    # Fixed return and no storage isolate the fan command from the building history.
    points = []
    for first_outdoor in (27., 30., 46.):
        raw = _remote_return_humidity_case([27.] * 2, [0.009] * 2)
        raw["nodes"][0].update(t=[first_outdoor, 30.], x=[0.009] * 2)
        raw["nodes"][1].update(x=0.009, v=0.)
        raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
        s = run(raw)
        points.append([s("vent_flow_rate", "return->AC"), s("aircon_power", "AC"),
                       s("thermal_temperature", "room"), s("humidity_x", "room")])
    points = np.asarray(points)
    assert np.all(np.diff(points[:, 0, 0]) > 0)
    for point in points[1:]:
        np.testing.assert_allclose(point[:, 1], points[0, :, 1], rtol=1e-6, atol=1e-8)
