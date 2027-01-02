"""Dual AUTO selects temperature boundaries from converged loads and temperatures."""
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
def test_direct_auto_keeps_newton_available(ambient, target, mode, tmp_path, monkeypatch):
    """An active-boundary correction must not suppress the accepted-step Newton solve."""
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
        final = out["metrics"]["hvac_final"]
        assert final == {k: stats[k] for k in ("steps", "final_coupled", "final_sequential")}
        assert "auto_stop_trial" not in out["metrics"]
        profile = out["metrics"].get("auto_band")
        if name == "auto":
            assert profile["steps"] == steps
            assert profile["attempts"] >= steps
            assert np.isfinite(profile["discarded_ms"])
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


@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("ambient, modes", [
    ([22.] * 8, [1] * 8),
    ([26.] * 8, [2] * 8),
    ([22., 26.] * 4, [1, 2] * 4),
])
def test_legacy_single_setpoint_auto(moist, ambient, modes):
    raw = dual_case()
    ac = raw["aircon"][0]
    del ac["heating_setpoint"], ac["cooling_setpoint"]
    ac["pre_temp"] = 24.
    raw["nodes"][0]["t"] = ambient
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    series = run(raw)
    np.testing.assert_allclose(series("thermal_temperature", "room"), 24., atol=.01)
    np.testing.assert_array_equal(series("aircon_operating_mode", "AC"), modes)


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
def test_dual_auto_no_load_one_accepted_candidate(moist, tmp_path, monkeypatch):
    """A room within the band needs neither an active boundary nor a second solve."""
    steps = 8
    raw = case("temperature_priority", count=steps, x=.005, outside_t=24., moist=moist)
    _configure_room(raw, 3600, True, 24., .005, 50., .2, 20., [0] * steps, "rh95")
    raw["nodes"][0]["t"] = [23., 24., 25., 24., 23., 25., 24., 23.]
    raw["nodes"][0]["x"] = [.005, .006, .007, .006, .005, .007, .006, .005]
    unit = raw["aircon"][0]

    def solve(name):
        meta, art = _run(raw, None, tmp_path / name, monkeypatch)
        assert meta["status"] == "ok"
        fields = {field: read_series(art, meta, field, key) for field, key in [
            ("thermal_temperature", "room"), ("humidity_x", "room"),
            ("vent_pressure", "room"), ("vent_mass_flow_rate", "AC->room"),
            ("aircon_operating_mode", "AC"), ("aircon_sensible_heat", "AC"),
            ("aircon_latent_heat", "AC"), ("aircon_power", "AC"),
        ]}
        return meta["metrics"], fields

    _, explicit = solve("off")
    del unit["pre_temp"]
    unit.update(mode="AUTO", heating_setpoint=20., cooling_setpoint=27.)
    metrics, actual = solve("auto")
    profile = metrics["auto_band"]
    assert profile["steps"] == profile["attempts"] == steps
    assert profile["discarded_coupled_iterations"] == 0
    assert profile["discarded_pressure_solve_calls"] == 0
    assert "auto_stop_trial" not in metrics
    np.testing.assert_array_equal(actual["aircon_operating_mode"], np.zeros(steps))
    for field in actual:
        np.testing.assert_allclose(actual[field], explicit[field], atol=1e-6, rtol=1e-6, err_msg=field)


def test_dual_auto_partial_restart(tmp_path, monkeypatch):
    """The second room crosses its cooling bound while the first is running."""
    from tests_py.test_room_humidity_control import connected_two_ac_case

    raw = connected_two_ac_case("temperature_priority")
    raw["nodes"][0].update(t=[29., 34., 33., 25., 29., 34.], x=[.005] * 6)
    for node in raw["nodes"][1:]:
        node.update(t=24., x=.005)
    for unit, target in zip(raw["aircon"], [27., 30.]):
        del unit["pre_temp"]
        unit.update(mode="AUTO", heating_setpoint=20., cooling_setpoint=target)
    out, art = _run(raw, None, tmp_path / "auto", monkeypatch)
    assert out["metrics"]["auto_band"]["attempts"] <= 8
    modes = [[2, 2, 2, 0, 2, 2], [0, 2, 2, 0, 0, 2]]
    for unit, schedule in zip(raw["aircon"], modes):
        np.testing.assert_array_equal(read_series(art, out, "aircon_operating_mode", unit["key"]), schedule)
        unit.pop("heating_setpoint")
        unit.update(mode=schedule, pre_temp=unit.pop("cooling_setpoint"))
    fixed, reference = _run(raw, None, tmp_path / "fixed", monkeypatch)
    for field, keys in [("thermal_temperature", ("room", "room2")), ("aircon_power", ("AC", "AC2"))]:
        for key in keys:
            np.testing.assert_allclose(read_series(art, out, field, key),
                                       read_series(reference, fixed, field, key), atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("moist", [False, True])
@pytest.mark.parametrize("solver", [None, "sequential_hvac"])
def test_final_transport_after_auto_retries(moist, solver, tmp_path, monkeypatch):
    """Boundary candidates do not contribute extra completed timesteps."""
    raw = dual_case()
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    out, _ = _run(raw, solver, tmp_path, monkeypatch)
    metrics = out["metrics"]
    final = metrics["hvac_final"]
    assert metrics["auto_band"]["attempts"] > final["steps"]
    assert final["steps"] == metrics["solve_timesteps"] == 8
    coupled = 0 if solver == "sequential_hvac" else 8
    assert final["final_coupled"] == coupled and final["final_sequential"] == 8 - coupled
    # The fixture has no pressure network, so dry AUTO selection is ineligible.
    assert "auto_hvac" not in metrics


@pytest.mark.parametrize("solver, coupled", [(None, 8), ("sequential_hvac", 0)])
def test_moist_final_transport_without_auto_selection(solver, coupled, tmp_path, monkeypatch):
    raw = case("temperature_priority", count=8, outside_t=34., x=.005, moist=True)
    _configure_room(raw, 3600, True, 27., .005, 50., .2, 27., [2] * 8, "rh95")
    out, _ = _run(raw, solver, tmp_path, monkeypatch)
    assert "auto_hvac" not in out["metrics"]
    assert out["metrics"]["hvac_final"] == {
        "steps": 8, "final_coupled": coupled, "final_sequential": 8 - coupled
    }
