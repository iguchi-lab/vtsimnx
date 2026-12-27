"""Control transitions of a remote-return ducted unit."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


def circuit(monkeypatch, pressure_reference=True):
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", "auto_hvac")
    for switch in ("HVAC_CONSTRAINTS", "DUCT_NEWTON", "DUCT_COOLING_LIMIT",
                   "DUCT_HEATING_LIMIT", "DUCT_MIN_SPEED"):
        monkeypatch.setenv("VTSIMNX_BETA_" + switch, "1")
    raw = fan_case(control="temperature_priority")
    for node in raw["nodes"][1:]:
        node["x"] = .005
    raw["nodes"][1].update(calc_p=not pressure_reference, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    return raw


def solve(raw, tmp_path):
    out, art = run_from_raw(raw_config=raw, run_id="duct_point", tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    def series(name, key="AC"):
        return np.asarray(read_series(art, out, name, key), dtype=float)

    return series, (art / "solver.log").read_text()


@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("enabled", [True, False])
@pytest.mark.parametrize("ambient", [40.3, 40.35, 40.6])
def test_wet_capacity_speed(balance, enabled, ambient, tmp_path, monkeypatch):
    raw = circuit(monkeypatch)
    if not enabled:
        monkeypatch.delenv("VTSIMNX_BETA_DUCT_MIN_SPEED")
    raw["simulation"]["ventilation_balance"] = balance
    raw["nodes"][0].update(t=[ambient] * 2 + [34.] * 8, x=[.018] * 10)
    s, log = solve(raw, tmp_path)
    heat = s("aircon_sensible_heat") + s("aircon_latent_heat")
    assert np.all(heat <= 7664.646 + .001)
    room = s("thermal_temperature", "room")
    if ambient == 40.6:
        assert room[1] > 27.
        assert heat[1] == pytest.approx(7664.646, abs=.01)
    else:
        assert room[1] == pytest.approx(27., abs=1e-5)
    # Independently check both the fan operating point and actual air-side load.
    def h(key):
        t = s("thermal_temperature", key)[1]
        return 1006*t + (2500800 + 1846*t)*s("humidity_x", key)[1]

    mdot = (s("vent_mass_flow_rate", "return->AC")[1] if balance == "mass"
            else 1.2*s("vent_flow_rate", "return->AC")[1])
    assert mdot * (h("return") - h("AC")) == pytest.approx(heat[1], abs=.03)
    assert s("aircon_latent_heat")[1] > 0.
    # Recover the speed ratio from the low-pressure segment of the fan curve.
    q = s("vent_flow_rate", "return->AC")[1]
    dp = s("vent_pressure")[1] - s("vent_pressure", "return")[1]
    q0, q1 = .5222222222, .3777777778
    speed = (q + np.sqrt(q*q + 4*q0*(q0-q1)*dp/200.))/(2*q0)
    assert 0 < dp < 200.*speed**2
    if ambient == 40.6:
        assert speed == pytest.approx(1., abs=1e-5)
    elif ambient == 40.3:
        # Dry sensible demand alone sets the fan when the capacity is slack.
        assert speed < .94
        assert heat[1] < 7664.646
    elif enabled:
        assert "[duct-min-speed] speed=" in log
        assert .94 < speed < .999
        assert 7664.636 <= heat[1]
    else:
        assert "[duct-min-speed]" not in log
        assert speed == pytest.approx(1., abs=1e-5)


@pytest.mark.parametrize("heating, moist", [(True, False), (False, False), (False, True), (True, True)])
@pytest.mark.parametrize("reference", [True, False])
@pytest.mark.parametrize("predict", [False, True])
def test_off_candidate_then_minimum_speed(heating, moist, reference, predict, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_EARLY_STOP", str(int(predict)))
    # Without a pressure reference the sequential path must reach the
    # same low-load operating point as the joint Newton solution.
    raw = circuit(monkeypatch, reference)
    if heating and moist:
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_HEATING_RESTART", "1")
    if moist:
        raw["simulation"].setdefault("coupling", {}).update(
            moisture_enabled=True, moist_enthalpy_enabled=True)
    mode = "HEATING" if heating else "COOLING"
    sign = 1 if heating else -1
    raw["nodes"].append(dict(key="buffer", t=27. + sign*8., x=.005))
    raw["thermal_branches"].append({"key": "buffer->return", "conductance": 300.})
    outside = 27. - sign*np.array([14, 2, 2, 14, 2, 0, -2, 2, 4, 3])
    raw["nodes"][0].update(t=outside.tolist(), x=[.005] * 10)
    raw["aircon"][0]["mode"] = [mode] * 8 + ["OFF", mode]
    s, log = solve(raw, tmp_path)
    if not reference:
        assert "restart at floor=" in log
    room = s("thermal_temperature", "room")
    heat = s("aircon_sensible_heat")
    flow = s("vent_flow_rate", "return->AC")
    for i in (1, 4):
        assert room[i] == pytest.approx(27., abs=1e-5)
        assert 0. < heat[i] < 760.  # no artificial minimum sensible output
        assert flow[i] == pytest.approx(.040208, abs=2e-6)
        lift = s("thermal_temperature")[i] - s("thermal_temperature", "return")[i]
        cp = 1006. + 1846.*.005
        assert sign*1.2*cp*flow[i]*lift == pytest.approx(heat[i], abs=.01)
        assert s("aircon_power")[i]*s("aircon_cop")[i] == pytest.approx(heat[i], abs=.02)
    for i in (6, 8):
        assert heat[i] == 0. and abs(flow[i]) < 1e-5
    assert heat[9] > 0.


@pytest.mark.parametrize("mode, sign", [("HEATING", 1), ("COOLING", -1)])
@pytest.mark.parametrize("dt, end", [(60, "00:09:00"), (600, "01:30:00"), (3600, "09:00:00")])
def test_early_stop_is_provisional(mode, sign, dt, end, tmp_path, monkeypatch):
    monkeypatch.setenv("VTSIMNX_AIRCON_PROFILE", "1")

    def trial(enabled, guarded=False):
        raw = circuit(monkeypatch)
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_EARLY_STOP", str(int(enabled)))
        raw["simulation"]["index"].update(timestep=dt, end=f"2000-01-01T{end}")
        outside = 27. - sign * np.array([2, 2, -3, -3, 6, 6, -3, -2, 6, 6])
        raw["nodes"][0].update(t=outside.tolist(), x=[.005] * 10)
        raw["aircon"][0]["mode"] = [mode] * 10
        if guarded:
            if sign == 1:
                raw["simulation"]["control"] = {"min_on_timesteps": 2}
            else:
                raw["aircon"][0]["min_off_seconds"] = dt
        out, art = run_from_raw(raw_config=raw, run_id=f"stop_{enabled}_{guarded}", tmp_base_dir=tmp_path,
                                add_aircon=True, add_capacity=True, add_surface=False, add_moisture_capacity=False)
        rows = out["metrics"]["aircon_profile"]["rows"]
        early = [r for r in rows if r[1] == "early_stop"]
        data = np.stack([read_series(art, out, field, key) for field, key in (
            ("thermal_temperature", "room"), ("humidity_x", "room"),
            ("aircon_sensible_heat", "AC"), ("vent_flow_rate", "return->AC"))])
        attempts = [line for line in (art / "solver.log").read_text().splitlines()
                    if "[beta-coupling] auto_hvac " in line]
        if not guarded:
            assert any("accepted=0 duct=1" in a and "accepted=1 duct=0" in b
                       for a, b in zip(attempts, attempts[1:]))
        return early, data, sum(r[3] for r in rows)

    off, ref, before = trial(False)
    early, state, after = trial(True)
    # Fixed-fan PT can now settle the ordinary ON trial in one pass.
    # An optional early STOP may tie that path, but must not add passes.
    assert not off and early and after <= before
    assert all(r[-2][0][3] and not r[-2][0][10] for r in early)
    assert state[2, 2] == 0 and np.any(state[2, 4:] > 0)
    np.testing.assert_array_equal(state[2] > 0, ref[2] > 0)
    np.testing.assert_allclose(state, ref, atol=1e-5, rtol=1e-6)
    assert not trial(True, guarded=True)[0]


@pytest.mark.parametrize("offset, accept", [(0.60, True), (0.25, False)])
def test_moist_duct_fan_only_after_stop_hold(offset, accept, tmp_path, monkeypatch):
    """Compare the solved OFF and recirculation points with the compressor stopped."""
    raw = circuit(monkeypatch, False)
    for flag in ("COUPLING", "HVAC_CONSTRAINTS", "DUCT_NEWTON", "DUCT_COOLING_LIMIT", "DUCT_HEATING_LIMIT"):
        monkeypatch.delenv("VTSIMNX_BETA_" + flag)
    raw["simulation"].setdefault("coupling", {}).update(
        moisture_enabled=True, moist_enthalpy_enabled=True)
    raw["nodes"].append(dict(key="buffer", t=19., x=.005))
    raw["thermal_branches"].append({"key": "buffer->return", "conductance": 300.})
    raw["nodes"][0].update(t=[41.] + [27. + offset] * 7 + [31., 41.], x=[.005] * 10)
    raw["aircon"][0]["mode"] = ["COOLING"] * 8 + ["OFF", "COOLING"]
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_MIN_SPEED", "0")
    off, _ = solve(raw, tmp_path / "baseline")
    monkeypatch.delenv("VTSIMNX_BETA_DUCT_MIN_SPEED")
    s, log = solve(raw, tmp_path / "candidate")
    assert "duct-fan-only trial" in log
    before = off("thermal_temperature", "room")[1]
    after = s("thermal_temperature", "room")[1]
    assert before > 27.2 and off("aircon_power")[1] == 0.
    assert s("aircon_sensible_heat")[1] == s("aircon_latent_heat")[1] == 0.
    flow = s("vent_flow_rate", "return->AC")
    if accept:
        assert abs(after - 27.) < .05
        assert flow[1] == pytest.approx(.040208, abs=2e-6)
        assert s("aircon_power")[1] == pytest.approx(26.733, abs=.01)
        assert s("aircon_cop")[1] == 0.
        assert s("humidity_x")[1] == pytest.approx(s("humidity_x", "return")[1], abs=1e-7)
    else:
        assert "duct-fan-only reverted" in log
        assert after == pytest.approx(before, abs=1e-5)
        assert abs(flow[1]) < 1e-5 and s("aircon_power")[1] == 0.
    assert abs(flow[8]) < 1e-5 and s("aircon_power")[8] == 0.
    assert s("aircon_sensible_heat")[9] > 0.


@pytest.mark.parametrize("dt, end", [(60, "00:09:00"), (300, "00:45:00"),
                                      (600, "01:30:00"), (3600, "09:00:00")])
def test_wet_heating_restart_switches(dt, end, tmp_path, monkeypatch):
    raw = circuit(monkeypatch, False)
    raw["simulation"]["index"].update(timestep=dt, end=f"2000-01-01T{end}")
    raw["simulation"].setdefault("coupling", {}).update(
        moisture_enabled=True, moist_enthalpy_enabled=True)
    raw["nodes"].append(dict(key="buffer", t=35., x=.005))
    raw["thermal_branches"].append({"key": "buffer->return", "conductance": 300.})
    raw["nodes"][0].update(t=[13., 25., 25., 13., 25., 27., 29., 25., 31., 13.], x=[.005] * 10)
    raw["aircon"][0]["mode"] = ["HEATING"] * 8 + ["OFF", "HEATING"]
    raw["aircon"][0]["min_off_seconds"] = 3 * dt
    switch = "VTSIMNX_BETA_DUCT_HEATING_RESTART"
    monkeypatch.delenv(switch, raising=False)
    baseline, _ = solve(raw, tmp_path / "default")
    monkeypatch.setenv(switch, "0")
    disabled, _ = solve(raw, tmp_path / "off")
    monkeypatch.setenv(switch, "1")
    enabled, log = solve(raw, tmp_path / "on")
    monkeypatch.setenv("VTSIMNX_BETA_DUCT_MIN_SPEED", "0")
    blocked, _ = solve(raw, tmp_path / "blocked")
    for field in ("aircon_sensible_heat", "aircon_power", "aircon_temperature_unmet"):
        np.testing.assert_array_equal(disabled(field), baseline(field))
        np.testing.assert_array_equal(blocked(field), baseline(field))
    assert "restart at floor=" in log
    assert enabled("aircon_temperature_unmet")[1] < baseline("aircon_temperature_unmet")[1]
    # A trial within a timestep must not start the off-duration clock.
    # After accepted shutdown at step 5, the heat request at step 7 is locked out.
    assert not enabled("aircon_sensible_heat")[5:9].any()
    assert enabled("aircon_sensible_heat")[9] > 0


def enthalpy_circuit(monkeypatch, reference):
    raw = circuit(monkeypatch, reference)
    for flag in ("COUPLING", "HVAC_CONSTRAINTS", "DUCT_NEWTON", "DUCT_COOLING_LIMIT",
                 "DUCT_HEATING_LIMIT", "DUCT_MIN_SPEED"):
        monkeypatch.delenv("VTSIMNX_BETA_" + flag)
    raw["simulation"].setdefault("coupling", {}).update(
        moisture_enabled=True, moist_enthalpy_enabled=True)
    return raw


@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("reference", [False, True])
def test_enthalpy_capacity_boost_uses_fan_speed(balance, reference, tmp_path, monkeypatch):
    """Flow can exceed design while the fan still has speed in reserve."""
    raw = enthalpy_circuit(monkeypatch, reference)
    raw["simulation"]["ventilation_balance"] = balance
    raw["nodes"][0].update(t=[40.6] * 2 + [34.] * 8, x=[.018] * 10)
    s, log = solve(raw, tmp_path)
    assert "最大側風量で要求設定を再評価" in log
    assert 27. < s("thermal_temperature", "room")[1] < 27.03
    q = s("vent_flow_rate", "return->AC")[1]
    dp = s("vent_pressure")[1] - s("vent_pressure", "return")[1]
    assert q == pytest.approx(.5222222222 - (.5222222222 - .3777777778) * dp / 200., abs=1e-5)
    heat = s("aircon_sensible_heat") + s("aircon_latent_heat")
    assert 7655 < heat[1] and np.all(heat <= 7664.646 + .001)

    def h(key):
        t = s("thermal_temperature", key)[1]
        return 1006*t + (2500800 + 1846*t)*s("humidity_x", key)[1]

    mass = s("vent_mass_flow_rate", "return->AC")[1] if balance == "mass" else 1.2*q
    assert mass * (h("return") - h("AC")) == pytest.approx(heat[1], abs=.03)


@pytest.mark.parametrize("mode,ambient,x,method", [
    ("HEATING", 0., .004, "none"),
    ("COOLING", 42., .018, "rh95"),
    ("COOLING", 42., .018, "bf"),
    ("COOLING", 42., .018, "coil_aoaf"),
    ("COOLING", 42., .018, "rh100"),
    ("COOLING", 42., .005, "none"),
    ("COOLING", 42., .018, "none"),
])
def test_reduced_capacity_balance(mode, ambient, x, method, tmp_path, monkeypatch):
    raw = enthalpy_circuit(monkeypatch, True)
    raw["nodes"][0].update(t=[ambient] * 10, x=[x] * 10)
    ac = raw["aircon"][0]
    ac.update(mode=[mode] * 10, pre_temp=20. if mode == "HEATING" else 27.)
    ac["ac_spec"]["latent_method"] = method
    s, log = solve(raw, tmp_path)
    rating = 1000 * ac["ac_spec"]["Q"][mode.lower()]["rtd"]

    def h(key):
        t = s("thermal_temperature", key)
        return 1006*t + (2500800 + 1846*t)*s("humidity_x", key)

    duty = 1.2 * s("vent_flow_rate", "return->AC") * abs(h("return") - h("AC"))
    total = s("aircon_sensible_heat") + s("aircon_latent_heat")
    np.testing.assert_allclose(duty, total, atol=.05, rtol=0)
    assert np.max(total) <= rating + .001
    assert np.max(total) >= rating - .05
    if mode == "HEATING" or (method == "none" and x == .005):
        np.testing.assert_allclose(s("humidity_x"), s("humidity_x", "return"), atol=1e-9, rtol=0)
    elif method == "none":
        # Even without active dehumidification the outlet cannot exceed saturation.
        assert np.any(s("humidity_x") < s("humidity_x", "return"))
    assert f"duct{mode.title()}Limited=1" in log


def test_sensible_duct_after_surface_condensation(tmp_path, monkeypatch):
    # The drain changes the thermal source on a floating surface in a
    # sensible PT solve; there is no need to tighten the humidity tolerance.
    raw = circuit(monkeypatch)
    monkeypatch.delenv("VTSIMNX_BETA_ROOM_CONDENSATION", raising=False)
    raw["simulation"]["coupling"] = dict(moisture_enabled=True, moist_enthalpy_enabled=False)
    raw["aircon"][0]["mode"] = ["HEATING"] * 10
    raw["nodes"][0].update(t=[16.] * 10, x=[.0095] * 10)
    for node in raw["nodes"][1:]:
        node["x"] = .0095
    raw["nodes"].extend([
        dict(key="cold", t=2., x=.003),
        dict(key="surface", type="layer", t=5., calc_t=True, calc_x=False)])
    raw["thermal_branches"].extend([
        dict(key="room->surface", type="conductance", subtype="convection", conductance=20.),
        dict(key="surface->cold", type="conductance", conductance=100.)])
    out, art = run_from_raw(raw_config=raw, run_id="sensible_condensation",
                            tmp_base_dir=tmp_path, add_aircon=True, add_capacity=True,
                            add_surface=False, add_moisture_capacity=False)
    events = out["metrics"]["surface_condensation"]
    assert events and all(e["surface"] == "surface" for e in events)
    auto = out["metrics"]["auto_hvac"]
    assert auto["final_coupled"] == auto["steps"], auto
    t = np.asarray(read_series(art, out, "thermal_temperature_layer", "surface"))
    room = np.asarray(read_series(art, out, "thermal_temperature", "room"))
    heat = np.zeros(len(t))
    for e in events:
        heat[e["step"]-1] += e["latent_W"]
    np.testing.assert_allclose(20. * (room-t) + heat, 100. * (t-2.), atol=.002, rtol=0)


def test_sensible_duct_retries_after_airflow_change(tmp_path, monkeypatch):
    # The controller changes speed after a fixed-fan trial. The new
    # physical boundary should reopen PT, including at startup with a
    # temporarily unanchored return or supply temperature.
    raw = circuit(monkeypatch)
    raw["nodes"].append(dict(key="buffer", t=19., x=.005))
    raw["thermal_branches"].append(dict(key="buffer->return", conductance=300.))
    outdoor = np.array([41., 29., 29., 41., 29., 27., 25., 29., 31., 30.])
    raw["nodes"][0].update(t=outdoor.tolist(), x=[.005]*10)
    raw["aircon"][0]["mode"] = ["COOLING"]*8 + ["OFF", "COOLING"]
    out, art = run_from_raw(raw_config=raw, run_id="sensible_airflow_retry",
                            tmp_base_dir=tmp_path, add_aircon=True, add_capacity=True,
                            add_surface=False, add_moisture_capacity=False)
    metrics = out["metrics"]
    assert metrics["pressure_solve_calls"] <= 12, metrics["pressure_solve_calls"]
    assert metrics["auto_hvac"]["final_coupled"] >= 7
    def s(field, key):
        return np.asarray(read_series(art, out, field, key), dtype=float)
    room = s("thermal_temperature", "room")
    supply = s("thermal_temperature", "supply")
    flow = s("vent_flow_rate", "supply->room")
    np.testing.assert_allclose(flow, s("vent_flow_rate", "room->return"), atol=2e-7, rtol=0)
    # The room's thermal capacity, outdoor conduction and two incoming
    # air streams close its sensible energy ledger independently.
    heat = (240000./3600.*(room-np.r_[27.,room[:-1]]) +
            (500.+1.2*.02*1006.)*(room-outdoor) +
            1.2*1006.*flow*(room-supply))
    np.testing.assert_allclose(heat, 0., atol=.03, rtol=0)
