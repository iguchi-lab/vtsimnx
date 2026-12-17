"""Stage 1 of #320: a numerical method change, with independent balances."""
from copy import deepcopy
from datetime import datetime, timedelta

import pytest

from .conftest import requires_solver
from .helpers import read_series, read_solver_log, run_from_raw
from .test_multiroom_vent import _raw_two_room_opening_case

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_dry_default_newton_vs_sequential(solver_workdir, monkeypatch, dt, balance):
    raw = _raw_two_room_opening_case()
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5 * dt)).isoformat())
    raw["simulation"]["ventilation_balance"] = balance
    raw["nodes"][0]["p"] = [20., 20., -20., -20., 20., 20.]
    raw["nodes"][1]["t"] = [5.] * 6
    edges = ("out_h->room_a", "room_a->room_b", "room_b->out_l")

    def solve(mode):
        if mode is None:
            monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        else:
            monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"dry_{mode}",
                                tmp_base_dir=solver_workdir, add_surface=False,
                                add_capacity=True, add_moisture_capacity=False)
        def series(name, key):
            return read_series(art, out, name, key)
        temps = [series("thermal_temperature", room) for room in ("room_a", "room_b")]
        flow = [series("vent_flow_rate", edge) for edge in edges]
        pressure = [series("vent_pressure", room) for room in ("room_a", "room_b")]
        mass = ([series("vent_mass_flow_rate", edge) for edge in edges] if balance == "mass"
                else [[1.2 * q for q in branch] for branch in flow])
        return temps, flow, pressure, mass, read_solver_log(art, out)

    ref = solve("0")
    new = solve(None)
    assert "[beta-coupling]" not in ref[-1]
    assert "[beta-coupling] newton_direct accepted=1" in new[-1]
    for derived, atol in ((0, 5e-5), (1, 2e-6), (2, 2e-4), (3, 2e-6)):
        for candidate, reference in zip(new[derived], ref[derived]):
            assert candidate == pytest.approx(reference, rel=0, abs=atol)
    ta, tb = new[0]
    m1, m2, m3 = new[3]
    # Independent backward-Euler balance using total thermal_mass, signed
    # mass flow and upstream temperature, not the solver's heat-rate output.
    prev_a, prev_b = 25., 15.
    for k in range(6):
        assert (m2[k] > 0) == (k not in (2, 3))
        assert abs(m1[k] - m2[k]) < 2e-6
        assert abs(m2[k] - m3[k]) < 2e-6
        qa = 1006. * (max(m1[k], 0.) * (10. - ta[k]) +
                     max(-m2[k], 0.) * (tb[k] - ta[k])) + 10. * (tb[k] - ta[k])
        qb = 1006. * (max(m2[k], 0.) * (ta[k] - tb[k]) +
                     max(-m3[k], 0.) * (5. - tb[k])) + 10. * (ta[k] - tb[k])
        # Float32 T differencing at 60 s can amplify serialization errors.
        assert abs(1e6 * (ta[k] - prev_a) / dt - qa) < 0.1
        assert abs(1e6 * (tb[k] - prev_b) / dt - qb) < 0.1
        prev_a, prev_b = ta[k], tb[k]


@pytest.mark.parametrize("excluded", ["humidity", "relaxation"])
def test_dry_default_only_applies_to_supported_inputs(solver_workdir, monkeypatch, excluded):
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    raw = _raw_two_room_opening_case()
    if excluded == "humidity":
        raw["simulation"]["calc_flag"]["x"] = True
        for node in raw["nodes"]:
            node["x"] = .005
        for node in raw["nodes"][2:]:
            node["calc_x"] = True
    else:
        raw["simulation"]["coupling"] = {"temperature_relaxation": 0.5}
    out, art = run_from_raw(raw_config=raw, run_id=f"dry_excluded_{excluded}",
                            tmp_base_dir=solver_workdir, add_surface=False,
                            add_capacity=True, add_moisture_capacity=False)
    assert "[beta-coupling]" not in read_solver_log(art, out)
