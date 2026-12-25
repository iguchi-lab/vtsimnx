"""Dual AUTO uses the free temperature of this step, including after a mode change."""
import numpy as np
import pytest

from app.builder import build_config
from app.builder.validate_common import ValidationError
from app.schemas.config import prepare_raw_config
from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.physics.test_coil_latent_continuity import _raw_coil_case
from tests_py.test_aircon_saturation import isolated_solver, run  # noqa: F401
from tests_py.test_rac_enthalpy_capacity import _configure_room, _run, case


def dual_case():
    raw = _raw_coil_case([.005] * 8, duct=True)
    raw["nodes"][0]["t"] = [18., 29., 24., 20., 27., 29., 18., 23.]
    raw["thermal_branches"][0]["conductance"] = 500.
    unit = raw["aircon"][0]
    del unit["pre_temp"]
    unit.update(mode="AUTO", heating_setpoint=20., cooling_setpoint=27.)
    return raw


@pytest.mark.parametrize("scheduled", [False, True])
def test_dual_auto(scheduled):
    raw = dual_case()
    if scheduled:
        raw["aircon"][0]["mode"] = [3, 3, 3, 3, 3, 0, 3, 3]
    series = run(raw)
    modes = [1, 2, 0, 0, 0, 0 if scheduled else 2, 1, 0]
    np.testing.assert_array_equal(series("aircon_operating_mode", "AC"), modes)
    np.testing.assert_allclose(series("thermal_temperature", "room"),
                               [20, 27, 24, 20, 27, 29 if scheduled else 27, 20, 23], atol=.01)
    assert np.all(series("aircon_power", "AC")[np.array(modes) == 0] == 0)


def test_dual_history_matches_explicit_replay(tmp_path):
    raw = dual_case()
    raw["nodes"][1].update(thermal_mass=360000., t=23.)
    raw["nodes"][0]["t"] = [16., 24., 32., 23., 17., 32., 17., 24.]

    def solve(name):
        prepared, _, _ = prepare_raw_config(raw, unknown_keys="error")
        out, art = run_from_raw(raw_config=prepared, run_id=name, tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=True, add_surface=False,
                                add_moisture_capacity=False)
        return {field: read_series(art, out, field, key) for field, key in [
            ("thermal_temperature", "room"), ("humidity_x", "room"),
            ("aircon_operating_mode", "AC"), ("aircon_power", "AC"),
        ]}

    trial = solve("dual")
    modes = [int(x) for x in trial["aircon_operating_mode"]]
    assert set(modes) == {0, 1, 2}
    unit = raw["aircon"][0]
    del unit["heating_setpoint"], unit["cooling_setpoint"]
    unit.update(mode=modes, pre_temp=[27. if m == 2 else 20. for m in modes])
    replay = solve("explicit")
    for field in trial:
        np.testing.assert_allclose(trial[field], replay[field], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("ambient, target, mode", [(12., 20., 1), (34., 27., 2)])
def test_stop_trial_keeps_newton_available(ambient, target, mode, tmp_path, monkeypatch):
    """A successful stop trial must not count as a retry of the main solve (#748)."""
    steps = 12
    raw = case("temperature_priority", count=steps, x=.005, outside_t=ambient, moist=False)
    _configure_room(raw, 3600, True, target, .005, 50., .2, target, [mode] * steps, "rh95")
    unit = raw["aircon"][0]

    def solve(name):
        out, art = _run(raw, None, tmp_path / name, monkeypatch)
        stats = out["metrics"]["auto_hvac"]
        assert stats["steps"] == steps
        rejected = {k for state in stats["by_state"].values() for k in state}
        assert not rejected & {"timestep_retry", "cooldown"}, stats
        assert stats["newton_accepted"] == steps, stats
        profile = out["metrics"].get("auto_stop_trial")
        if name == "auto":
            assert profile["steps"] == steps
            assert profile["reused_steps"] == 0
            assert profile["trial_coupled_iterations"] > 0
            assert profile["main_coupled_iterations"] == out["metrics"]["coupled_iterations"]
            assert np.isfinite(profile["trial_ms"]) and profile["trial_ms"] > 0
            assert np.isfinite(profile["main_ms"]) and profile["main_ms"] > 0
        else:
            assert profile is None
        return {field: read_series(art, out, field, key) for field, key in [
            ("thermal_temperature", "room"), ("aircon_operating_mode", "AC"), ("aircon_power", "AC")]}

    explicit = solve("explicit")
    del unit["pre_temp"]
    unit.update(mode="AUTO", heating_setpoint=20., cooling_setpoint=27.)
    actual = solve("auto")
    np.testing.assert_array_equal(actual["aircon_operating_mode"], [mode] * steps)
    for field in explicit:
        np.testing.assert_allclose(actual[field], explicit[field], atol=1e-3, rtol=1e-5)


def test_legacy_single_setpoint_auto():
    raw = dual_case()
    ac = raw["aircon"][0]
    del ac["heating_setpoint"], ac["cooling_setpoint"]
    ac["pre_temp"] = 24.
    raw["nodes"][0]["t"] = [22.] * 8
    series = run(raw)
    np.testing.assert_allclose(series("thermal_temperature", "room"), 24., atol=.01)
    np.testing.assert_array_equal(series("aircon_operating_mode", "AC"), np.ones(8))


@pytest.mark.parametrize("changes", [
    {"heating_setpoint": None}, {"cooling_setpoint": 20}, {"cooling_setpoint": 19},
    {"pre_temp": 24}, {"control_mode": "humidity_priority"}, {"mode": "HEATING"},
])
def test_dual_invalid(changes):
    raw = dual_case()
    raw["aircon"][0].update(changes)
    with pytest.raises((ValueError, ValidationError), match="setpoint"):
        build_config(raw, output_path=None, add_surface=False, add_aircon=True)


@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("heat", [20., 21.])
def test_reuse_stopped_trial_matches_off_replay(moist, heat, tmp_path, monkeypatch):
    steps = 8
    raw = case("temperature_priority", count=steps, x=.005, outside_t=24., moist=moist)
    _configure_room(raw, 3600, True, 24., .005, 50., .2, heat, [0] * steps, "rh95")
    raw["nodes"][0]["t"] = [23., 24., 25., 24., 23., 25., 24., 23.]
    raw["nodes"][0]["x"] = [.005, .006, .007, .006, .005, .007, .006, .005]
    unit = raw["aircon"][0]

    def solve(name):
        out, art = _run(raw, None, tmp_path / name, monkeypatch)
        assert out["status"] == "ok"
        result = {field: read_series(art, out, field, key) for field, key in [
            ("thermal_temperature", "room"), ("humidity_x", "room"),
            ("vent_pressure", "room"), ("vent_mass_flow_rate", "AC->room"),
            ("aircon_operating_mode", "AC"), ("aircon_sensible_heat", "AC"),
            ("aircon_latent_heat", "AC"), ("aircon_power", "AC"),
        ]}
        return out["metrics"], result

    _, explicit = solve("off")
    del unit["pre_temp"]
    unit.update(mode="AUTO", heating_setpoint=heat, cooling_setpoint=27.)
    metrics, actual = solve("auto")
    profile = metrics["auto_stop_trial"]
    assert profile["steps"] == steps
    # With a different initial requested setpoint the first prediction is
    # deliberately discarded. After the OFF step both setpoints agree.
    assert profile["reused_steps"] == steps - int(heat != 20.), profile
    assert profile["reused_coupled_iterations"] > 0
    assert profile["main_coupled_iterations"] + profile["reused_coupled_iterations"] == metrics["coupled_iterations"]
    assert profile["trial_pressure_solve_calls"] >= profile["reused_pressure_solve_calls"]
    if heat == 20.:
        assert profile["main_coupled_iterations"] == 0
        assert profile["main_ms"] == 0
    np.testing.assert_array_equal(actual["aircon_operating_mode"], np.zeros(steps))
    for field in actual:
        np.testing.assert_allclose(actual[field], explicit[field], atol=1e-6, rtol=1e-6, err_msg=field)
