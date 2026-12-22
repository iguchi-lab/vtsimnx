"""Isolated physical regression for the default PTX HVAC command owner (#416).

Run explicitly alongside the 2276 existing regression cases. No beta switches.
"""
import numpy as np
import pytest

from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_duct_operating_point import circuit, solve


@pytest.mark.parametrize("heating", [True, False])
def test_default_remote_return_minimum_command(heating, tmp_path, monkeypatch):
    raw = circuit(monkeypatch, False)
    for flag in ("COUPLING", "HVAC_CONSTRAINTS", "DUCT_NEWTON",
                 "DUCT_COOLING_LIMIT", "DUCT_HEATING_LIMIT", "DUCT_MIN_SPEED",
                 "DUCT_HEATING_RESTART", "DUCT_EARLY_STOP"):
        monkeypatch.delenv("VTSIMNX_BETA_" + flag, raising=False)
    sign = 1 if heating else -1
    mode = "HEATING" if heating else "COOLING"
    raw["nodes"].append(dict(key="buffer", t=27. + sign*8., x=.005))
    raw["thermal_branches"].append({"key": "buffer->return", "conductance": 300.})
    outside = 27. - sign*np.array([14, 2, 2, 14, 2, 0, -2, 2, 4, 3])
    raw["nodes"][0].update(t=outside.tolist(), x=[.005] * 10)
    raw["aircon"][0]["mode"] = [mode] * 8 + ["OFF", mode]

    s, log = solve(raw, tmp_path)
    assert "restart at floor=" in log
    assert "空調風量先行補正" not in log
    room = s("thermal_temperature", "room")
    heat = s("aircon_sensible_heat")
    flow = s("vent_flow_rate", "return->AC")
    for i in (1, 4):
        assert room[i] == pytest.approx(27., abs=1e-5)
        assert 0. < heat[i] < 760.
        assert flow[i] == pytest.approx(.040208, abs=2e-6)
        lift = s("thermal_temperature")[i] - s("thermal_temperature", "return")[i]
        cp = 1006. + 1846.*.005
        assert sign*1.2*cp*flow[i]*lift == pytest.approx(heat[i], abs=.01)
        assert s("aircon_power")[i]*s("aircon_cop")[i] == pytest.approx(heat[i], abs=.02)
    for i in (6, 8):
        assert heat[i] == 0. and abs(flow[i]) < 1e-5
    assert heat[9] > 0.


@pytest.mark.parametrize("method", ["bf_fixed", "bf", "coil_aoaf"])
def test_default_capacity_recovers_sensible_command_within_step(method, tmp_path, monkeypatch):
    from tests_py.test_coil_boundary import solve as solve_coil

    # The unflagged run must satisfy the unchanged independent room heat,
    # water, coil enthalpy, power and equipment capacity ledgers in solve_coil.
    _, data = solve_coil(method, 3600, True, tmp_path, monkeypatch, explicit=False)
    flow = data[-1]
    # The last two hours have identical temperature demand after the higher
    # load arrives. A provisional full-flow capacity probe must not become
    # the final fan command for one hour before returning to the sensible law.
    np.testing.assert_allclose(data[1, 8:10], 27., atol=1e-4, rtol=0)
    assert 0. < flow[7] < flow[8]
    assert flow[8] == pytest.approx(flow[9], abs=2e-6, rel=0.)
    assert data[4, 4] == 0. and abs(flow[4]) < 1e-5
