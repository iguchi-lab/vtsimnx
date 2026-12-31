"""Reduced humidity recheck of an apparently capacity-limited RAC."""
from __future__ import annotations

import pytest

from .conftest import requires_solver
from .helpers import assert_artifact_no_nan_inf, read_series, run_from_raw
from .test_hvac_onoff import _raw_hvac_onoff_case
from .test_multiroom_vent import _raw_two_room_opening_case


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("pressure", [True, False])
@pytest.mark.parametrize("conductance,feasible", [(70., True), (130., False)])
@pytest.mark.parametrize("method", ["rh95", "bf", "coil_aoaf"])
def test_rac_capacity_recheck(solver_workdir, monkeypatch, conductance, feasible, method, pressure):
    # Initial moisture is high but dry outdoor air rapidly changes the inlet
    # X. The smaller heat load can meet the setpoint with the actual X;
    # the larger heat load must still use the normal capacity controller.
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    raw = _raw_two_room_opening_case()
    raw["simulation"]["calc_flag"].update(x=True, p=pressure)
    raw["simulation"]["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": False}
    raw["simulation"]["ventilation_balance"] = "mass"
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.018 if room else [.003] * 6,
                    t=26. if room else [40.] * 6)
    for node in raw["nodes"]:
        if not pressure:
            node["calc_p"] = False
    for branch in raw["ventilation_branches"]:
        if pressure:
            branch["area"] *= .01
        else:
            branch.update(type="fixed_flow", vol=.012)
            branch.pop("alpha")
            branch.pop("area")
    raw["thermal_branches"].append(
        dict(key="out_h->room_a", type="conductance", conductance=conductance)
    )
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    ac = raw["aircon"][0]
    ac.update(model="RAC", set="room_a", outside="out_h", pre_temp=26., mode=["COOLING"] * 6)
    ac["ac_spec"]["latent_method"] = method
    if method == "coil_aoaf":
        ac["ac_spec"]["Ao"] = 4.84
    ac["ac_spec"]["Q"]["cooling"]["max"] = 1.8
    out, art = run_from_raw(raw_config=raw, run_id="capacity_recheck",
                            tmp_base_dir=solver_workdir, add_aircon=True,
                            add_surface=False, add_moisture_capacity=False)
    temperature = read_series(art, out, "thermal_temperature", "room_a")
    sensible = read_series(art, out, "aircon_sensible_heat", "AC1")
    latent = read_series(art, out, "aircon_latent_heat", "AC1")
    assert_artifact_no_nan_inf(art, out)
    assert all(abs(qs) + abs(ql) <= 1800.001 for qs, ql in zip(sensible, latent))
    final = out["metrics"]["hvac_final"]
    if pressure:
        auto = out["metrics"]["auto_hvac"]
        assert auto["newton_selected"] == auto["steps"] == 6
        assert not any("cooldown" in state for state in auto["by_state"].values())
        assert final == {k: auto[k] for k in ("steps", "final_coupled", "final_sequential")}
        assert auto["fallback"] == 0
    assert final["steps"] == final["final_coupled"] == 6
    assert final["final_sequential"] == 0
    if feasible:
        assert temperature == pytest.approx([26.] * 6, abs=1e-5)
    else:
        assert min(temperature) > 26.

    # The dry room balance uses c_pa. Equipment duty splits the inlet-to-
    # outlet enthalpy change at mean X and mean T (no reheat here).
    mass = read_series(art, out, "vent_mass_flow_rate", "room_a->AC1")
    supply = read_series(art, out, "thermal_temperature", "AC1")
    x_in = read_series(art, out, "humidity_x", "room_a")
    x_out = read_series(art, out, "humidity_x", "AC1")
    adv = read_series(art, out, "thermal_heat_rate_advection", "advection_AC1->room_a")
    for m, ti, to, xi, xo, qa, qs, ql in zip(
            mass, temperature, supply, x_in, x_out, adv, sensible, latent):
        dry = m * 1006. * (ti - to)
        vapor = m * 1846. * (xi + xo) / 2 * (ti - to)
        assert -qa == pytest.approx(dry, abs=.001)
        assert qs == pytest.approx(dry + vapor, abs=.001)
        assert ql == pytest.approx(m * (2500800. + 1846. * (ti + to) / 2) * (xi - xo), abs=.001)
    assert max(qs + qa for qs, qa in zip(sensible, adv)) > 1.
