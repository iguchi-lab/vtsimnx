"""Independent heat balance and fan operating point for a ducted unit."""
import numpy as np
import pytest

from tests_py.physics.helpers import read_series, run_from_raw
from tests_py.test_aircon_saturation import isolated_solver  # noqa: F401
from tests_py.test_humidistat_fan_network import fan_case


@pytest.mark.parametrize("solver,joint,reference,cooling", [
    ("sequential_hvac", False, False, False),
    ("auto_hvac", False, False, False),
    ("newton_hvac", False, False, False),
    ("auto_hvac", True, True, False),
    ("auto_hvac", True, True, True),
    ("newton_hvac", True, True, False),
    ("auto_hvac", True, False, False),
])
def test_heat_driven_fan(solver, joint, reference, cooling, tmp_path, monkeypatch):
    if joint:
        monkeypatch.setenv("VTSIMNX_BETA_DUCT_NEWTON", "1")
    else:
        monkeypatch.delenv("VTSIMNX_BETA_DUCT_NEWTON", raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
    monkeypatch.setenv("VTSIMNX_BETA_COUPLING", solver)
    raw = fan_case(control="temperature_priority")
    ambient = [21, 19, 18, 15, 14, 17, 20, 15, 19, 18]
    if reference:
        # The fixed external flows balance. Fix only the pressure gauge,
        # keeping the room heat balance and remote AC setpoint active.
        raw["nodes"][1]["calc_p"] = False
    if cooling:
        ambient = [33, 35, 36, 38, 39, 37, 34, 38, 35, 36]
    raw["nodes"][0].update(t=ambient, x=[0.005] * 10)
    for node in raw["nodes"][1:]:
        node.update(x=0.005)
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = 0.06
    raw["aircon"][0]["mode"] = ["COOLING" if cooling else "HEATING"] * 9 + ["OFF"]
    raw["nodes"][1]["thermal_mass"] = 240000.
    raw["nodes"][2]["thermal_mass"] = 25000.
    return_loss = joint and reference and not cooling and solver == "auto_hvac"
    if return_loss:
        # Closing the loop: speed changes the return temperature and therefore Q.
        raw["nodes"][2].pop("thermal_mass")
        raw["nodes"][2]["v"] = 0.
        raw["thermal_branches"].append({"key": "outside->return", "conductance": 40.})
    out, art = run_from_raw(raw_config=raw, run_id=solver, tmp_base_dir=tmp_path,
                            add_aircon=True, add_capacity=True, add_surface=False,
                            add_moisture_capacity=False)

    if solver == "auto_hvac":
        counts = out["metrics"]["auto_hvac"]["by_state"]["duct"]
        # Prescribed fan speed and floating pressure both retain a coupled
        # transport solve. All nine operating steps must be accepted.
        assert counts["accepted"] == 9
        assert counts.get("newton_step", 0) == 0
        final = out["metrics"]["hvac_final"]
        assert final["final_coupled"] == final["steps"] == 10
        assert final["final_sequential"] == 0

    def series(name, key):
        return np.asarray(read_series(art, out, name, key))

    # Constant setpoint, no room storage. Above minimum and below rated heat.
    heat = (500. + 1.2 * 1006. * 0.02) * np.abs(27. - np.asarray(ambient[:-1]))
    if return_loss:
        heat += 40. * (series("thermal_temperature", "return")[:-1] - np.asarray(ambient[:-1]))
    np.testing.assert_allclose(series("thermal_temperature", "room")[:-1], 27., atol=1e-4)
    # The room uses dry sensible heat, while the actual coil uses moist-air
    # enthalpy. All nodes have X=0.005, so the coil is purely sensible, with
    # cp_moist = cp_dry + cp_v * X. Keep the fan law on the room heat demand.
    coil_heat = heat * (1006. + 1846. * 0.005) / 1006.
    np.testing.assert_allclose(series("aircon_sensible_heat", "AC")[:-1], coil_heat, atol=0.01)
    np.testing.assert_allclose(series("aircon_latent_heat", "AC")[:-1], 0., rtol=0., atol=0.01)
    speed = heat / (7664.646 if cooling else 7733.992)
    rise = (series("vent_pressure", "AC") - series("vent_pressure", "return"))[:-1]
    # Independent low-pressure segment of the scaled fan curve.
    assert np.all((rise > 0.) & (rise < 200. * speed**2))
    expected = speed * (0.5222222222 - (0.5222222222 - 0.3777777778) * rise / (200. * speed**2))
    flow = series("vent_flow_rate", "return->AC")
    np.testing.assert_allclose(flow[:-1], expected, rtol=0.002, atol=1e-6)
    for key in ("AC->supply", "supply->room", "room->return"):
        np.testing.assert_allclose(series("vent_flow_rate", key), flow, rtol=0, atol=1e-6)
    if joint and reference:
        # Exclude startup (rated curve initialization) and shutdown.
        np.testing.assert_allclose(flow[1:-1], expected[1:], rtol=2e-6, atol=1e-7)
        supply = series("thermal_temperature", "AC")[:-1]
        ret = series("thermal_temperature", "return")[:-1]
        np.testing.assert_allclose(1.2 * 1006. * flow[:-1] * (supply - ret),
                                   -heat if cooling else heat, atol=0.01)
    # Independent coil ledger for every numerical route. Check actual
    # inlet/outlet states rather than using the controller's reported duty.
    ti = series("thermal_temperature", "return")[:-1]
    to = series("thermal_temperature", "AC")[:-1]
    xi = series("humidity_x", "return")[:-1]
    xo = series("humidity_x", "AC")[:-1]
    # fan_case explicitly selects volume balance at standard density.
    mass = 1.2 * flow[:-1]
    hi = 1006. * ti + (2500800. + 1846. * ti) * xi
    ho = 1006. * to + (2500800. + 1846. * to) * xo
    np.testing.assert_allclose(mass * np.abs(ho-hi), coil_heat, atol=0.01)
    assert abs(flow[-1]) < 1e-4
