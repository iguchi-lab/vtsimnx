"""Stages 1 and 2 of #320: a numerical method change, with independent balances."""
from copy import deepcopy
from functools import lru_cache
import hashlib
import json
from pathlib import Path
from datetime import datetime, timedelta

import pytest

from .conftest import requires_solver
from .helpers import assert_final_ptx_steps, read_series, read_solver_log, run_from_raw
from .test_multiroom_vent import _raw_two_room_opening_case

pytestmark = [pytest.mark.physics, requires_solver]


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_dry_default_newton_vs_sequential(solver_workdir, monkeypatch, dt, balance):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=False)


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("seed_mode", ["newton", "picard", "anderson"])
def test_legacy_warm_start_aliases(solver_workdir, monkeypatch, dt, balance, seed_mode):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=False,
                    seed_mode=seed_mode)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("enthalpy", [False, True], ids=["sensible", "enthalpy"])
def test_humidity_solver_selection(solver_workdir, monkeypatch, dt, balance, enthalpy):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=enthalpy)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_moist_newton_vs_sequential(solver_workdir, monkeypatch, dt, balance):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_repeat")


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("dry_storage", [True, False])
@pytest.mark.parametrize("source", ["vapor_injection", "room_evaporation"])
def test_moist_newton_sources(solver_workdir, monkeypatch, dt, dry_storage, source):
    _check_non_hvac(solver_workdir, monkeypatch, dt, "mass", humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", dry_storage=dry_storage, source=source)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("initial", [.002, .008])
def test_moist_newton_buffer(solver_workdir, monkeypatch, dt, balance, initial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", buffer_initial=initial)


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("scenario", ["storage", "vapour", "evaporation", "buffer"])
def test_reduced_ptx_real_network(solver_workdir, monkeypatch, dt, balance, scenario):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", dry_storage=scenario != "evaporation",
                    source={"vapour": "vapor_injection", "evaporation": "room_evaporation"}.get(scenario),
                    buffer_initial=.008 if scenario == "buffer" else None)


@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_reduced_ptx_one_pass_after_startup(solver_workdir, monkeypatch, balance):
    """Reuse the already balanced water solution instead of repeating PTX."""
    raw = _raw_two_room_opening_case()
    raw["simulation"]["ventilation_balance"] = balance
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    raw["nodes"][0]["p"] = [6., 6., -6., -6., 6., 6.]
    for node, t, x in zip(raw["nodes"], (20.,22.,20.,20.), (.007,.008,.008,.008)):
        node.update(t=t, x=x, calc_x=node["key"].startswith("room_"))
    for branch, area in zip(raw["ventilation_branches"], (.025,.04,.025)):
        branch["area"] = area
    raw["nodes"][2].update(moisture_capacity=18., moisture_capacity_unit="kg/(kg/kg)")
    raw["ventilation_branches"][0].update(
        humidity_generation=[1e-5,2e-6,1e-5,2e-6,1e-5,2e-6], humidity_source_type="vapor_injection")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_coupled")
    out, art = run_from_raw(raw_config=raw, run_id=f"one_pass_{balance}",
                            tmp_base_dir=solver_workdir, add_surface=False,
                            add_moisture_capacity=True)
    trials = [line for line in read_solver_log(art,out).splitlines()
              if "[beta-coupling] newton_moist_coupled " in line]
    # The existing startup check forces two passes on the first timestep.
    # Subsequent steps need just one accepted trial, without weakening that guard.
    assert len(trials) == 7, '\n'.join(trials)
    assert all("accepted=1" in line and "xEliminated=3 " in line for line in trials), trials
    assert not out["metrics"].get("room_condensation")


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
@pytest.mark.parametrize("buffer_initial", [None, .008])
def test_reduced_ptx_dry_wall(solver_workdir, monkeypatch, dt, balance, buffer_initial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", buffer_initial=buffer_initial, wall_count=1)


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_reduced_ptx_large_wall(solver_workdir, monkeypatch, dt, balance):
    # Wall layers + fixed temperature-history nodes far exceed the former
    # 64-vertex limit; only four P/T and three water unknowns remain.
    _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", buffer_initial=.008, wall_count=96)


@lru_cache(maxsize=1)
def _surface_reference_cases():
    doc = json.loads((Path(__file__).with_name("fixtures") / "ptx_surface_main.json").read_text(encoding="utf-8"))
    assert doc["format"] == 1
    assert doc["main_sha"] == "05a63fb624a8b397c56d131085a7ca8193f56b19"
    assert doc["main_tree"] == "e8ea4c93216ed12fb0c2fd829f2c8549320b2546"
    assert doc["reference_binary_sha256"] == "d348d40d7cf82bcbcfd47771b15b0727bd4c4ab5b760d601d59d3575183572fb"
    assert len(doc["cases"]) == 4
    return doc["cases"]


def _assert_phase_ptx(log, drains):
    import re
    assert_final_ptx_steps(log, 6)
    parts = re.split(r"\[ts=(\d+)\] \[連成\] タイムステップ終了[^\n]*\n", log)
    assert len(parts) == 13
    for chunk, index in zip(parts[::2], parts[1::2]):
        trial = [line for line in chunk.splitlines() if "[beta-coupling]" in line and "accepted=" in line]
        assert trial
        assert "[受入検査] 最終状態整合" in chunk[chunk.rfind(trial[-1]):]
    assert list(map(int, parts[1::2])) == list(range(1, 7))
    assert drains and all(0 <= k < 6 and v > 0. for k, v in drains.items())


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("balance", ["volume", "mass"])
def test_reduced_ptx_keeps_surface_drain(solver_workdir, monkeypatch, dt, balance):
    """A dry-wall trial cannot suppress existing condensation and drain balances."""
    raw = _raw_two_room_opening_case()
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    raw["simulation"]["ventilation_balance"] = balance
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    raw["nodes"][0]["p"] = [20., 20., -20., -20., 20., 20.]
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(t=24. if room else 25., x=.012, calc_x=room)
    raw["nodes"].append(dict(key="W", type="layer", t=10., calc_t=False, calc_x=False))
    raw["thermal_branches"].append(
        dict(key="room_a->W", type="conductance", subtype="convection", conductance=10.))
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)

    def solve():
        monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_coupled")
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id="moist_wall_ptx",
                                tmp_base_dir=solver_workdir, add_surface=False,
                                add_moisture_capacity=False)
        temps = [read_series(art, out, "thermal_temperature", room)
                 for room in ("room_a", "room_b")]
        humidity = [read_series(art, out, "humidity_x", room) for room in ("room_a", "room_b")]
        flows = [read_series(art, out,
                             "vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate", edge)
                 for edge in ("out_h->room_a", "room_a->room_b", "room_b->out_l")]
        if balance == "volume":
            flows = [[1.2*q for q in f] for f in flows]
        events = out["metrics"]["surface_condensation"]
        assert events and all(e["room"] == "room_a" and e["surface"] == "W" for e in events)
        assert not out["metrics"]["room_condensation"]
        return temps, humidity, flows, {e["step"]-1: e["kg_s"] for e in events}, read_solver_log(art, out)

    candidate = solve()
    _assert_phase_ptx(candidate[-1], candidate[3])
    # Reference vectors generated by the independent pinned main solver.
    # No historical solver is run in the formal regression.
    key = hashlib.sha256(json.dumps({"raw":raw,"add_surface":False,"add_moisture_capacity":False},
                                   sort_keys=True,separators=(",",":"),allow_nan=False).encode()).hexdigest()
    reference = _surface_reference_cases()[key]["series"]
    assert [len(b) for b in candidate[:3]] == [2,2,3]
    assert [len(b) for b in reference] == [2,2,3]
    for block, tolerance in ((0, .002), (1, 1e-6), (2, 2e-6)):
        for val, expected in zip(candidate[block], reference[block]):
            assert len(val) == len(expected) == 6
            assert val == pytest.approx(expected, abs=tolerance, rel=0)
    ta, tb = candidate[0]
    xa, xb = candidate[1]
    m1, m2, m3 = candidate[2]
    prev_t, prev_x = 24., .012
    def h(t, x):
        return 1006.*t + (2500800.+1846.*t)*x

    for k in range(6):
        drain = candidate[3].get(k, 0.)
        qa = max(m1[k], 0.)*(h(25., .012)-h(ta[k],xa[k]))
        qa += max(-m2[k], 0.)*(h(tb[k],xb[k])-h(ta[k],xa[k]))
        qa += 10.*(tb[k]-ta[k]) + 10.*(10.-ta[k])
        qa -= drain*(2500800.+1846.*10.)
        storage = (1e6*(ta[k]-prev_t) + 60.*(
            xa[k]*(2500800.+1846.*ta[k])-prev_x*(2500800.+1846.*prev_t)))/dt
        wa = max(m1[k], 0.)*(.012-xa[k]) + max(-m2[k], 0.)*(xb[k]-xa[k])
        assert abs(storage-qa) < .1
        assert abs(60.*(xa[k]-prev_x)/dt-wa+drain) < 2e-8
        prev_t, prev_x = ta[k], xa[k]


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("enthalpy,source", [(True,None), (True,"vapor_injection"),
                                             (False,None), (False,"room_evaporation")])
@pytest.mark.parametrize("buffer_initial", [None, .008])
def test_reduced_ptx_moist_density(solver_workdir, monkeypatch, dt, enthalpy, source, buffer_initial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, "mass", humidity=True, enthalpy=enthalpy,
                    moist_trial="newton_moist_coupled", buffer_initial=buffer_initial,
                    source=source, moist_density=True)


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("source", [None, "vapor_injection"])
def test_moist_density_mixing_row(solver_workdir, monkeypatch, dt, source):
    _check_non_hvac(solver_workdir, monkeypatch, dt, "mass", humidity=True, enthalpy=True,
                    moist_trial="newton_moist_coupled", source=source, moist_density=True,
                    massless_a=True)


def _non_hvac_reference_key(raw, dry_storage, buffer_initial, reference_mode):
    # Key the complete raw fixture and builder inputs, not pytest ordering or labels.
    payload = {"raw": raw, "dry_storage": dry_storage, "buffer_initial": buffer_initial,
               "reference_mode": reference_mode}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


@lru_cache(maxsize=1)
def _non_hvac_reference_cases():
    path = Path(__file__).with_name("fixtures") / "ptx_non_hvac_main.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["format"] == 1
    assert doc["main_sha"] == "05a63fb624a8b397c56d131085a7ca8193f56b19"
    assert doc["main_tree"] == "e8ea4c93216ed12fb0c2fd829f2c8549320b2546"
    assert doc["reference_binary_sha256"] == "d348d40d7cf82bcbcfd47771b15b0727bd4c4ab5b760d601d59d3575183572fb"
    assert doc["reference_tests"] == 178
    return doc["cases"]


def _check_non_hvac(solver_workdir, monkeypatch, dt, balance, humidity, enthalpy=False,
                    moist_trial=None, dry_storage=True, source=None, buffer_initial=None, seed_mode=None,
                    wall_count=0, concentration_basis=None, moist_density=False, massless_a=False):
    raw = _raw_two_room_opening_case()
    raw["simulation"]["index"].update(
        timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5 * dt)).isoformat())
    raw["simulation"]["ventilation_balance"] = balance
    if massless_a:
        raw["nodes"][2]["v"] = 0.
    inventory_a = 0. if massless_a else 60.
    if moist_density:
        raw["simulation"]["ventilation_density"] = "moist"
        raw["simulation"]["ventilation_opening_density"] = "upwind"
    raw["nodes"][0]["p"] = [20., 20., -20., -20., 20., 20.]
    raw["nodes"][1]["t"] = [5.] * 6
    edges = ("out_h->room_a", "room_a->room_b", "room_b->out_l")

    tracers = []
    if concentration_basis:
        raw["simulation"]["calc_flag"]["c"] = True
        raw["simulation"]["concentration_basis"] = concentration_basis
        for node, c in zip(raw["nodes"], (400., 600., 1100., 900.)):
            node.update(c=c, calc_c=node["key"].startswith("room_"))
        raw["nodes"][2]["beta"] = .0001
        raw["ventilation_branches"][0]["eta"] = .2
        raw["ventilation_branches"][1]["dust_generation"] = 3.

    generation = [0., 1e-5, 2e-5, 0., 1e-5, 0.] if source else [0.] * 6
    if source:
        raw["ventilation_branches"][0].update(humidity_generation=generation, humidity_source_type=source)
    if not dry_storage:
        for node in raw["nodes"][2:]:
            node.pop("thermal_mass", None)

    if humidity:
        raw["simulation"]["calc_flag"]["x"] = True
        raw["simulation"]["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": enthalpy}
        for node, x in zip(raw["nodes"], (.006, .003, .004, .005)):
            node["x"] = x
            node["calc_x"] = node["key"].startswith("room_")

    # Dry wall chain with independently stored previous temperatures. Its
    # room-side convection surface remains above dewpoint in this fixture.
    wall_capacity = 300000. / max(1, wall_count)
    wall_g = 100. * max(1, wall_count-1)
    walls = [f"W{i}" for i in range(wall_count)]
    if walls:
        raw["nodes"] += [dict(key=w, type="layer", t=20., calc_t=True, calc_x=False,
                              x=0., thermal_mass=wall_capacity) for w in walls]
        raw["thermal_branches"] += [
            dict(key=f"room_a->{walls[0]}", type="conductance", subtype="convection", conductance=20.),
            dict(key=f"{walls[-1]}->out_l", type="conductance", subtype="conduction", conductance=10.),
        ] + [dict(key=f"{a}->{b}", type="conductance", subtype="conduction", conductance=wall_g)
             for a,b in zip(walls, walls[1:])]

    buffer_capacity = 18.
    if buffer_initial is not None:
        raw["nodes"][2].update(moisture_capacity=buffer_capacity, moisture_capacity_unit="kg/(kg/kg)")

    def solve(mode):
        monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
        if mode in ("newton_moist_repeat", "newton_moist_coupled"):
            monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", mode)
        elif mode is None:
            monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        else:
            monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        if buffer_initial is None:
            out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"non_hvac_{humidity}_{mode}",
                                    tmp_base_dir=solver_workdir, add_surface=False,
                                    add_capacity=dry_storage, add_moisture_capacity=False)
        else:
            from app.builder import build_config
            import app.solver_runner as sr

            cfg = build_config(deepcopy(raw), output_path=None, add_aircon=False, add_surface=False,
                               add_capacity=True, add_moisture_capacity=True)
            material, = [n for n in cfg["nodes"] if n.get("subtype") == "moisture"]
            material["x"] = buffer_initial
            cfg["simulation"].setdefault("log", {})["verbosity"] = 1
            out = sr.run_solver(cfg, run_id=f"moist_buffer_{mode}", write_manifest=False)
            assert out.get("status") == "ok", out.get("error")
            art = sr.resolve_artifact_path(out["artifact_dir"])

        if concentration_basis:
            from .test_ptx_concentration import check_transport
            tracers.append(check_transport(art, out, dt, balance, concentration_basis))

        def series(name, key):
            return read_series(art, out, name, key)
        temps = [series("thermal_temperature", room) for room in ("room_a", "room_b")]
        if walls:
            temps += [series("thermal_temperature_layer", w) for w in walls]
            assert not out["metrics"].get("surface_condensation")
        flow = [series("vent_flow_rate", edge) for edge in edges]
        pressure = [series("vent_pressure", room) for room in ("room_a", "room_b")]
        mass = ([series("vent_mass_flow_rate", edge) for edge in edges] if balance == "mass"
                else [[1.2 * q for q in branch] for branch in flow])
        x = [series("humidity_x", room) for room in ("room_a", "room_b")] if humidity else []
        if buffer_initial is not None:
            x.append(series("humidity_x", material["key"]))
        return temps, flow, pressure, mass, x, read_solver_log(art, out)

    reference_mode = None if moist_trial else "0"
    reference_key = _non_hvac_reference_key(raw, dry_storage, buffer_initial, reference_mode)
    frozen = _non_hvac_reference_cases()[reference_key]
    ref = frozen["series"]
    if concentration_basis:
        tracers.append(frozen["tracers"])
    elif frozen["tracers"]:
        raise AssertionError("Unexpected concentration reference")
    # Exercise the existing Newton path that continues into the moisture solve.
    mode = "newton_hvac" if humidity else None
    new = solve(moist_trial or seed_mode)
    assert_final_ptx_steps(new[-1], 6)
    if moist_trial:
        # Both the legacy name and the new name select the single reduced method.
        trials = [line for line in new[-1].splitlines() if "[beta-coupling] newton_moist_coupled " in line]
        assert len(trials) >= 6, trials
        expected = 3 if buffer_initial is not None else 2
        assert any("accepted=1" in line and f"xEliminated={expected} " in line
                   for line in trials), trials
        if walls:
            assert any("accepted=1" in line and f"walls={wall_count} " in line and "reused=1 " in line
                       for line in trials), trials
        assert all(("direct=1" in line) == ("accepted=1" in line) for line in trials)
        assert any("accepted=1" in line for line in trials), trials
    for derived, atol in ((0, 5e-5), (1, 2e-6), (2, 2e-4), (3, 2e-6), (4, 2e-8)):
        assert len(new[derived]) == len(ref[derived])
        for candidate, reference in zip(new[derived], ref[derived]):
            assert len(candidate) == len(reference) == 6
            assert candidate == pytest.approx(reference, rel=0, abs=atol)
    if concentration_basis:
        assert len(tracers) == 2 and len(tracers[1]) == len(tracers[0]) == 2
        for candidate, reference in zip(tracers[1], tracers[0]):
            assert len(candidate) == len(reference) == 6
            assert candidate == pytest.approx(reference, rel=0, abs=.002)
    ta, tb = new[0][:2]
    prev_w = [20.] * wall_count
    m1, m2, m3 = new[3]
    # Independent backward-Euler balance using total thermal_mass, signed
    # mass flow and upstream temperature, not the solver's heat-rate output.
    prev_a, prev_b = 25., 15.
    if humidity:
        xa, xb = new[4][:2]
        previous_material = buffer_initial
        prev_xa, prev_xb = .004, .005
        assert len(xa) == len(xb) == 6
    for k in range(6):
        assert (m2[k] > 0) == (k not in (2, 3))
        assert abs(m1[k] - m2[k]) < 2e-6
        assert abs(m2[k] - m3[k]) < 2e-6
        if moist_density:
            # Independent ideal-gas density and opening-law audit at the
            # accepted P/T/X, not the solver's density/heat-rate diagnostics.
            ps = (raw["nodes"][0]["p"][k], new[2][0][k], new[2][1][k], 0.)
            ts = (10., ta[k], tb[k], 5.)
            xs = (.006, xa[k], xb[k], .003)
            for j, area in enumerate((.5, 1., .5)):
                q = new[1][j][k]
                upstream = j if q >= 0. else j+1
                dry = 101325./(287.055*(ts[upstream]+273.15))/(1.+xs[upstream]/.622)
                rho = dry*(1.+xs[upstream])
                dp = ps[j]-ps[j+1]
                expected = .7*area*(2.*abs(dp)/rho)**.5*(1. if dp >= 0. else -1.)
                assert q == pytest.approx(expected, abs=2e-6, rel=0.)
                assert new[3][j][k] == pytest.approx(q*dry, abs=2e-6, rel=0.)
        qa = 1006. * (max(m1[k], 0.) * (10. - ta[k]) +
                     max(-m2[k], 0.) * (tb[k] - ta[k])) + 10. * (tb[k] - ta[k])
        qb = 1006. * (max(m2[k], 0.) * (ta[k] - tb[k]) +
                     max(-m3[k], 0.) * (5. - tb[k])) + 10. * (ta[k] - tb[k])
        if enthalpy:
            # Add upstream vapour advection and subtract vapour storage.
            def vapour(t, x):
                return (2500800. + 1846.*t)*x

            va, vb = vapour(ta[k], xa[k]), vapour(tb[k], xb[k])
            qa += max(m1[k], 0.)*(vapour(10., .006)-va) + max(-m2[k], 0.)*(vb-va)
            qb += max(m2[k], 0.)*(va-vb) + max(-m3[k], 0.)*(vapour(5., .003)-vb)
            qa -= inventory_a*(va-vapour(prev_a, prev_xa))/dt
            qb -= 60.*(vb-vapour(prev_b, prev_xb))/dt
        # Float32 T differencing at 60 s can amplify serialization errors.
        if source == "vapor_injection":
            qa += generation[k] * (2500800. + 1846.*ta[k])
        if walls:
            tw = [values[k] for values in new[0][2:]]
            qa += 20. * (tw[0]-ta[k])
            neighbor_t = [ta[k], *tw, 5.]
            for i, value in enumerate(tw):
                g_left = 20. if i == 0 else wall_g
                g_right = 10. if i == wall_count-1 else wall_g
                wall_heat = g_left*(neighbor_t[i]-value) + g_right*(neighbor_t[i+2]-value)
                assert abs(wall_capacity * (value-prev_w[i]) / dt - wall_heat) < .1
            prev_w = tw
        capacity = 1e6 if dry_storage else 0.
        assert abs(capacity * (ta[k] - prev_a) / dt - qa) < 0.1
        assert abs(capacity * (tb[k] - prev_b) / dt - qb) < 0.1
        prev_a, prev_b = ta[k], tb[k]
        if humidity:
            # 50 m³ per room, reference dry air density 1.2 kg/m³.
            wa = max(m1[k], 0.) * (.006 - xa[k]) + max(-m2[k], 0.) * (xb[k] - xa[k])
            wb = max(m2[k], 0.) * (xa[k] - xb[k]) + max(-m3[k], 0.) * (.003 - xb[k])
            if buffer_initial is not None:
                # The builder uses G = C/dt. Check both sides of the exchange
                # independently, including the material history after reversal.
                current = new[4][2][k]
                exchange = buffer_capacity * (xa[k] - current) / dt
                if k == 0:
                    assert (exchange > 0.) == (buffer_initial < .004)
                assert abs(buffer_capacity * (current - previous_material) / dt - exchange) < 2e-8
                wa -= exchange
                previous_material = current
            assert abs(inventory_a * (xa[k] - prev_xa) / dt - wa - generation[k]) < 2e-8
            assert abs(60. * (xb[k] - prev_xb) / dt - wb) < 2e-8
            prev_xa, prev_xb = xa[k], xb[k]


@pytest.mark.parametrize("dt", [60, 3600])
@pytest.mark.parametrize("initial", [None, .002, .008])
def test_sensible_transport_with_generation(solver_workdir, monkeypatch, dt, initial):
    _check_non_hvac(solver_workdir, monkeypatch, dt, "mass", humidity=True,
                    source="room_evaporation", buffer_initial=initial)


def _assert_legacy_two_room_balance(raw, out, art):
    """Audit the accepted states of the two-room fixtures with optional recirculating RACs."""
    from .helpers import assert_artifact_no_nan_inf

    assert_final_ptx_steps(read_solver_log(art, out), 6)
    assert_artifact_no_nan_inf(art, out)
    assert not out["metrics"].get("room_condensation")
    assert not out["metrics"].get("surface_condensation")
    sim = raw["simulation"]
    dt = sim["index"]["timestep"]
    enthalpy = sim.get("coupling", {}).get("moist_enthalpy_enabled", False)
    humidity = sim["calc_flag"]["x"]
    assert sim["ventilation_balance"] == "volume"
    nodes = {node["key"]: node for node in raw["nodes"]}
    rooms = ("room_a", "room_b")
    outside = ("out_h", "out_l")
    edges = ("out_h->room_a", "room_a->room_b", "room_b->out_l")
    series = lambda field, key: read_series(art, out, field, key)
    flow = lambda key: [1.2 * q for q in series("vent_flow_rate", key)]

    def boundary(key, field):
        v = nodes[key][field]
        return v if isinstance(v, list) else [v]*6

    t = {r: series("thermal_temperature",r) for r in rooms}
    t.update({r: boundary(r,"t") for r in outside})
    x = {r: series("humidity_x",r) for r in rooms} if humidity else {r:[0.]*6 for r in rooms}
    x.update({r: boundary(r,"x") if humidity else [0.]*6 for r in outside})
    m1,m2,m3 = [flow(e) for e in edges]
    prev_t = {r:nodes[r]["t"] for r in rooms}
    prev_x = {r:nodes[r]["x"] if humidity else 0. for r in rooms}
    vap = lambda a,b: (2500800.+1846.*a)*b
    h = lambda a,b: 1006.*a + (vap(a,b) if enthalpy else 0.)
    coils = []
    for unit in raw.get("aircon", []):
        key, room = unit["key"],unit["set"]
        coils.append((unit, series("thermal_temperature",key), series("humidity_x",key),
                      flow(f"{room}->{key}"),flow(f"{key}->{room}"),
                      series("aircon_sensible_heat",key),series("aircon_latent_heat",key)))
    for k in range(6):
        assert abs(m1[k]-m2[k])<2e-6 and abs(m2[k]-m3[k])<2e-6
        for room, left, right, inlet, outlet in (
                ("room_a","out_h","room_b",m1,m2), ("room_b","room_a","out_l",m2,m3)):
            tr,xr=t[room][k],x[room][k]
            other = "room_b" if room=="room_a" else "room_a"
            heat=(max(inlet[k],0.)*(h(t[left][k],x[left][k])-h(tr,xr)) +
                  max(-outlet[k],0.)*(h(t[right][k],x[right][k])-h(tr,xr)) +
                  10.*(t[other][k]-tr))
            water=max(inlet[k],0.)*(x[left][k]-xr)+max(-outlet[k],0.)*(x[right][k]-xr)
            for unit,ts,xs,mi,ms,q,latent in coils:
                if unit["set"] != room:
                    continue
                assert abs(mi[k]-ms[k]) < 2e-8
                assert -.02 <= q[k]+latent[k] <= 1000.*unit["ac_spec"]["Q"]["cooling"]["max"]+.02
                assert latent[k] >= -.02
                if unit["mode"][k] == "OFF":
                    assert abs(q[k]) < .001 and abs(latent[k]) < .001
                if ms[k] > 1e-6:
                    assert xs[k] <= xr+1e-8
                    assert q[k]+latent[k] == pytest.approx(ms[k]*(h(tr,xr)-h(ts[k],xs[k])),abs=.03)
                heat += ms[k]*(h(ts[k],xs[k])-h(tr,xr))
                water += ms[k]*(xs[k]-xr)
            storage=1e6*(tr-prev_t[room])/dt
            if enthalpy:
                storage += 60.*(vap(tr,xr)-vap(prev_t[room],prev_x[room]))/dt
            assert abs(storage-heat) < .1
            if humidity:
                assert abs(60.*(xr-prev_x[room])/dt-water)<2e-8
            prev_t[room],prev_x[room]=tr,xr


@pytest.mark.parametrize("excluded", ["uncoupled", "relaxation", "condensation", "enthalpy", "humidity_relaxation"])
def test_dry_default_only_applies_to_supported_inputs(solver_workdir, monkeypatch, excluded):
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    raw = _raw_two_room_opening_case()
    if excluded != "relaxation":
        coupling = {"moisture_enabled": excluded != "uncoupled"}
        raw["simulation"]["coupling"] = coupling
        if excluded == "condensation":
            monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
        elif excluded == "enthalpy":
            coupling["moist_enthalpy_enabled"] = True
        elif excluded == "humidity_relaxation":
            coupling["humidity_relaxation"] = 0.5
        raw["simulation"]["calc_flag"]["x"] = True
        for node in raw["nodes"]:
            node["x"] = .005
        for node in raw["nodes"][2:]:
            node["calc_x"] = True
    else:
        raw["simulation"]["coupling"] = {"temperature_relaxation": 0.5}
    out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"dry_excluded_{excluded}",
                            tmp_base_dir=solver_workdir, add_surface=False,
                            add_capacity=True, add_moisture_capacity=False)
    log = read_solver_log(art, out)
    if excluded == "enthalpy":
        assert "[beta-coupling] newton_moist_coupled accepted=1" in log
        assert all("newton_moist_coupled" in line for line in log.splitlines() if "[beta-coupling]" in line)
    _assert_legacy_two_room_balance(raw, out, art)


@pytest.mark.parametrize("case", ["moist_density_isolated", "relaxed", "disabled"])
def test_moist_newton_stagnant_and_unsupported_rows(solver_workdir, monkeypatch, case):
    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": case != "disabled"}
    if case == "moist_density_isolated":
        sim["ventilation_density"] = "moist"
        sim["ventilation_balance"] = "mass"
        raw["nodes"].append(dict(key="isolated", v=0., t=20., x=.004, calc_x=True,
                                 calc_t=False, calc_p=False))
        # Keep the stagnant node in the input graph with a stopped flow.
        raw["ventilation_branches"].append(dict(key="out_h->isolated", vol=0.))
    elif case == "relaxed":
        sim["coupling"]["temperature_relaxation"] = 0.5
    for node, x in zip(raw["nodes"], (.006, .003, .004, .005)):
        node.update(x=x, calc_x=node["key"].startswith("room_"))

    def run(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"fallback_{mode}",
                                 tmp_base_dir=solver_workdir, add_surface=False,
                                 add_moisture_capacity=False)
        assert_final_ptx_steps(read_solver_log(path, out), 6)
        if case == "moist_density_isolated":
            x = read_series(path, out, "humidity_x", "isolated")
            assert len(x) == 6 and all(abs(value - .004) < 1e-9 for value in x)
            return [read_series(path, out, "humidity_x", room) for room in ("room_a", "room_b")], read_solver_log(path, out)
        _assert_legacy_two_room_balance(raw, out, path)
        data = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert data
        return data, read_solver_log(path, out)

    ref, _ = run("0")
    trial, log = run("newton_moist_repeat")
    if case == "moist_density_isolated":
        assert "[beta-coupling] newton_moist_coupled accepted=1" in log
        for actual, expected in zip(trial, ref):
            assert list(actual) == pytest.approx(list(expected), abs=1e-7)
        return
    assert_final_ptx_steps(log, 6)
    assert trial == ref


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
def test_moist_newton_direct_return_fallback(solver_workdir, monkeypatch, dt):
    """A passive trial must never bypass the RAC control and latent update."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import read_series_matrix, assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.013, t=30. if room else 34.)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=26.,
                            mode=["OFF"]*3 + ["COOLING"]*3)
    # Temperature-priority fleets now use reduced PTX; humidity-priority
    # equipment must still remain on the ordinary controller.
    idle = deepcopy(raw["aircon"][0])
    idle.update(key="AC2",set="room_b",mode=["OFF"]*6,control_mode="humidity_priority",pre_rh=60.)
    raw["aircon"].append(idle)

    def run(mode, independent=False):
        monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
        monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
        if mode is not None:
            monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT" if independent else "VTSIMNX_BETA_COUPLING", mode)
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=f"rac_{mode}_{independent}",
                                 tmp_base_dir=solver_workdir, add_aircon=True,
                                 add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(path, out)
        _assert_legacy_two_room_balance(raw, out, path)
        _, rows = read_series_matrix(path, out, "aircon_sensible_heat")
        assert len(rows) == 6
        assert all(abs(row[0]) < 1e-3 for row in rows[:3])
        assert any(abs(row[0]) > 1. for row in rows[3:])
        data = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert "humidity.x.f32.bin" in data and "thermal.temperature.f32.bin" in data
        return data, read_solver_log(path, out)

    ref, _ = run("0")
    for mode, independent in [(None, False), ("newton_moist_repeat", False), ("newton_moist_repeat", True)]:
        trial, log = run(mode, independent)
        assert_final_ptx_steps(log, 6)
        assert trial == ref


@pytest.mark.parametrize("dt", [60, 300, 600, 3600])
@pytest.mark.parametrize("balance", ["mass", "volume"])
@pytest.mark.parametrize("model", ["RAC", "CRIEPI"])
def test_reduced_ptx_direct_heating(solver_workdir, monkeypatch, dt, balance, model):
    """Fixed-return heating has a water-mixing row, no dehumidifier row."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, end=(datetime(2000, 1, 1) + timedelta(seconds=5*dt)).isoformat())
    sim["ventilation_balance"] = balance
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    for node, t, x in zip(raw["nodes"], (5.,5.,22.,20.), (.003,.003,.004,.005)):
        node.update(calc_x=node["key"].startswith("room_"), t=t, x=x)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["thermal_branches"].append(dict(key="out_h->room_a", type="conductance", conductance=80.))
    generation = [0., 1e-6, 2e-6, 0., 1e-6, 2e-6]
    raw["ventilation_branches"][0].update(humidity_generation=generation, humidity_source_type="vapor_injection")
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    unit = raw["aircon"][0]
    unit.update(set="room_a", outside="out_h", pre_temp=22., mode=["HEATING"]*6, model=model)
    if model == "RAC":
        unit["ac_spec"]["dualcompressor"] = False

    def run(label):
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=label, tmp_base_dir=solver_workdir,
                                add_aircon=True, add_surface=False, add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key: read_series(art,out,field,key), read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    ref, _ = run("direct_heat_reference")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_coupled")
    s, log = run("direct_heat_reduced_ptx")
    accepted = [line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any("setpoints=1 " in line and "xEliminated=3 " in line for line in accepted), log[-12000:]
    assert "Supersaturation:" not in log
    ta,tb,ts = (s("thermal_temperature",k) for k in ("room_a","room_b","AC1"))
    xa,xb,xs = (s("humidity_x",k) for k in ("room_a","room_b","AC1"))
    q = s("aircon_sensible_heat","AC1")
    latent = s("aircon_latent_heat","AC1")
    field = "vent_mass_flow_rate" if balance == "mass" else "vent_flow_rate"
    ratio = 1. if balance == "mass" else 1.2
    m1,m2,m3,mi,ms = [[ratio*v for v in s(field,k)] for k in
        ("out_h->room_a","room_a->room_b","room_b->out_l","room_a->AC1","AC1->room_a")]
    h = lambda t,x: 1006.*t + (2500800.+1846.*t)*x
    vap = lambda t,x: (2500800.+1846.*t)*x
    pa,pb,pxa,pxb = 22.,20.,.004,.005
    for k in range(6):
        a,b,sa = ta[k],tb[k],ts[k]
        x,y,sx = xa[k],xb[k],xs[k]
        assert abs(m1[k]-m2[k]) < 2e-6 and abs(m2[k]-m3[k]) < 2e-6
        assert mi[k] == pytest.approx(ms[k],abs=2e-8)
        if ms[k] > 1e-6:
            assert sx == pytest.approx(x,abs=1e-8)
            assert q[k] == pytest.approx(ms[k]*(h(sa,sx)-h(a,x)),abs=.02)
        assert abs(latent[k]) < .02
        assert -.02 <= q[k] <= 5400.02
        # Independent room heat and water balance, including signed upstream
        # transport, room storage, vapor storage and the actual coil flow.
        wa = max(m1[k],0.)*(.003-x) + max(-m2[k],0.)*(y-x) + ms[k]*(sx-x) + generation[k]
        wb = max(m2[k],0.)*(x-y) + max(-m3[k],0.)*(.003-y)
        assert abs(60.*(x-pxa)/dt-wa) < 2e-8
        assert abs(60.*(y-pxb)/dt-wb) < 2e-8
        qa = (max(m1[k],0.)*(h(5.,.003)-h(a,x)) + max(-m2[k],0.)*(h(b,y)-h(a,x)) +
              ms[k]*(h(sa,sx)-h(a,x)) + 10.*(b-a) + 80.*(5.-a) + generation[k]*(2500800.+1846.*a))
        qb = max(m2[k],0.)*(h(a,x)-h(b,y)) + max(-m3[k],0.)*(h(5.,.003)-h(b,y)) + 10.*(a-b)
        assert abs(1e6*(a-pa)/dt+60.*(vap(a,x)-vap(pa,pxa))/dt-qa) < .1
        assert abs(1e6*(b-pb)/dt+60.*(vap(b,y)-vap(pb,pxb))/dt-qb) < .1
        pa,pb,pxa,pxb = a,b,x,y
    for field,keys,atol in (("thermal_temperature",("room_a","room_b","AC1"),.001),
                           ("humidity_x",("room_a","room_b","AC1"),2e-7),
                           ("aircon_sensible_heat",("AC1",),.25)):
        for key in keys:
            assert s(field,key) == pytest.approx(ref(field,key),rel=0,abs=atol)


@pytest.mark.parametrize("dt", [60, 3600])
def test_reduced_ptx_direct_heating_capacity_transition(solver_workdir, monkeypatch, dt):
    """A frozen-setpoint trial must not move the physical maximum or OFF state."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    n = 8
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"] = "mass"
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    raw["nodes"][0].update(p=[20.]*n,t=[5.,5.,5.,-10.,-10.,5.,5.,5.],
                           x=[.0025]*3+[.001]*2+[.0025]*3)
    raw["nodes"][1].update(p=[0.]*n,t=5.,x=.003)
    for node in raw["nodes"][2:]:
        node.update(t=22.,x=.004,calc_x=True)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["thermal_branches"].append(dict(key="out_h->room_a",type="conductance",conductance=220.))
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a",outside="out_h",pre_temp=22.,mode=["HEATING"]*5+["OFF"]+["HEATING"]*2)

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key: read_series(art,out,field,key),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    ref,_=run("heating_limit_reference")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("heating_limit_reduced")
    q=s("aircon_sensible_heat","AC1")
    t=s("thermal_temperature","room_a")
    assert abs(q[5])<.02
    assert all(-.02<=v<=5400.02 for v in q)
    assert min(t[3:5])<21.99  # physical capacity shortage, not a falsely maintained setpoint
    assert "Supersaturation:" not in log
    for field,key,atol in (("thermal_temperature","room_a",.03),
                           ("humidity_x","room_a",2e-7),
                           ("aircon_sensible_heat","AC1",5.)):
        assert s(field,key)==pytest.approx(ref(field,key),rel=0,abs=atol)


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("units", [2,4])
def test_reduced_ptx_direct_heating_fleet(solver_workdir, monkeypatch, dt, balance, units):
    """Independent setpoint rows; one stopped unit does not disable the fleet."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw=_raw_two_room_opening_case()
    sim=raw["simulation"]
    n=8
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"]=balance
    sim["calc_flag"]["x"]=True
    sim["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    rooms=[f"R{k}" for k in range(units)]
    coils=[f"AC{k}" for k in range(units)]
    chain=["L",*rooms,"O"]
    edges=[f"{a}->{b}" for a,b in zip(chain,chain[1:])]
    raw["nodes"]=[dict(key="L",t=5.,x=.003,p=20.),dict(key="O",t=5.,x=.003,p=0.)]+[
        dict(key=k,t=22.,x=.004,v=50.,thermal_mass=3e5,calc_p=True,calc_t=True,calc_x=True) for k in rooms]
    raw["ventilation_branches"]=[dict(key=e,type="simple_opening",alpha=.7,area=.008) for e in edges]
    raw["thermal_branches"]=[dict(key=f"L->{k}",type="conductance",conductance=70.) for k in rooms]
    prototype=_raw_hvac_onoff_case()["aircon"][0]
    raw["aircon"]=[]
    for ac,room in zip(coils,rooms):
        unit=deepcopy(prototype)
        unit.update(key=ac,set=room,outside="L",mode=["HEATING"]*n)
        raw["aircon"].append(unit)
    raw["aircon"][-1]["mode"]=["HEATING"]*3+["OFF"]*2+["HEATING"]*3

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key: read_series(art,out,field,key),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    ref,_=run("fleet_ref")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("fleet_ptx")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any(f"setpoints={units} " in line and f"xEliminated={2*units} " in line for line in accepted), log[-12000:]
    assert any(f"setpoints={units-1} " in line for line in accepted), accepted
    assert "Supersaturation:" not in log
    t={k:s("thermal_temperature",k) for k in [*rooms,*coils]}
    x={k:s("humidity_x",k) for k in [*rooms,*coils]}
    for k in ("L","O"):
        t[k]=[5.]*n; x[k]=[.003]*n
    field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    ratio=1. if balance=="mass" else 1.2
    flow=lambda edge: [ratio*v for v in s(field,edge)]
    m=[flow(e) for e in edges]
    h=lambda a,b: 1006.*a+(2500800.+1846.*a)*b
    vapor=lambda a,b: (2500800.+1846.*a)*b
    for i,(room,ac) in enumerate(zip(rooms,coils)):
        q=s("aircon_sensible_heat",ac)
        latent=s("aircon_latent_heat",ac)
        mi,ms=flow(f"{room}->{ac}"),flow(f"{ac}->{room}")
        prev,prev_x=22.,.004
        if i==units-1:
            assert all(abs(v)<.02 for v in q[3:5])
        for k in range(n):
            a,xi,sa,sx=t[room][k],x[room][k],t[ac][k],x[ac][k]
            left,right=chain[i],chain[i+2]
            assert abs(m[i][k]-m[i+1][k])<2e-6
            assert abs(mi[k]-ms[k])<2e-8
            assert -.02<=q[k]<=5400.02 and abs(latent[k])<.02
            if ms[k]>1e-6:
                assert sx==pytest.approx(xi,abs=1e-8)
                assert q[k]==pytest.approx(ms[k]*(h(sa,sx)-h(a,xi)),abs=.03)
            water=(max(m[i][k],0.)*(x[left][k]-xi)+max(-m[i+1][k],0.)*(x[right][k]-xi)+
                   ms[k]*(sx-xi))
            assert abs(60.*(xi-prev_x)/dt-water)<2e-8
            heat=(max(m[i][k],0.)*(h(t[left][k],x[left][k])-h(a,xi))+
                  max(-m[i+1][k],0.)*(h(t[right][k],x[right][k])-h(a,xi))+
                  ms[k]*(h(sa,sx)-h(a,xi))+70.*(5.-a))
            assert abs(3e5*(a-prev)/dt+60.*(vapor(a,xi)-vapor(prev,prev_x))/dt-heat)<.1
            prev,prev_x=a,xi
        assert t[room]==pytest.approx(ref("thermal_temperature",room),rel=0,abs=.002)
        assert x[room]==pytest.approx(ref("humidity_x",room),rel=0,abs=2e-7)
        assert q==pytest.approx(ref("aircon_sensible_heat",ac),rel=0,abs=.5)


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("units", [2,4])
@pytest.mark.parametrize("with_hrv", [False,True])
def test_reduced_ptx_direct_cooling_fleet(solver_workdir, monkeypatch, dt, balance, units, with_hrv, mixed=False):
    """Wet interacting cooling coils and an OFF interval share one water reduction."""
    import numpy as np
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw=_raw_two_room_opening_case()
    sim=raw["simulation"]
    n=8
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"]=balance
    sim["calc_flag"]["x"]=True
    sim["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    rooms=[f"R{k}" for k in range(units)]
    coils=[f"AC{k}" for k in range(units)]
    targets=[34.5 if mixed and k%2 else 26. for k in range(units)]
    chain=["L",*rooms,"O"]
    edges=[f"{a}->{b}" for a,b in zip(chain,chain[1:])]
    raw["nodes"]=[dict(key="L",t=34.,x=.015,p=20.),dict(key="O",t=34.,x=.015,p=0.)]+[
        dict(key=k,t=target,x=.015,v=50.,thermal_mass=3e5,calc_p=True,calc_t=True,calc_x=True) for k,target in zip(rooms,targets)]
    raw["ventilation_branches"]=[dict(key=e,type="simple_opening",alpha=.7,area=.008) for e in edges]
    raw["thermal_branches"]=[dict(key=f"L->{k}",type="conductance",conductance=130.) for k in rooms]
    prototype=_raw_hvac_onoff_case()["aircon"][0]
    raw["aircon"]=[]
    for ac,room,target in zip(coils,rooms,targets):
        unit=deepcopy(prototype)
        mode="HEATING" if target==34.5 else "COOLING"
        unit.update(key=ac,set=room,outside="L",mode=[mode]*n,pre_temp=target,vol=.1)
        method=("rh95","bf","coil_aoaf")[len(raw["aircon"])%3]
        unit["ac_spec"].update(latent_method=method,bf=.2,Af=.133,Ao=4.84)
        unit["ac_spec"]["Q"]["cooling"]["max"]=5.4
        raw["aircon"].append(unit)
    last_mode=raw["aircon"][-1]["mode"][0]
    raw["aircon"][-1]["mode"]=[last_mode]*3+["OFF"]*2+[last_mode]*3
    if with_hrv:
        raw["heat_recovery_vent"]=[dict(key=f"H{k}",outdoor="L",room=room,vol=.01,
            recovery="total" if k%2==0 else "sensible",eta_t=.8,eta_x=.6) for k,room in enumerate(rooms)]

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key: read_series(art,out,field,key),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    ref,_=run("cool_fleet_ref")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("cool_fleet_ptx")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    expected_x=(4 if with_hrv else 2)*units
    assert any(f"setpoints={units} " in line and f"xEliminated={expected_x} " in line and
               (not with_hrv or f"recoveryRows={2*units} " in line) for line in accepted), log[-12000:]
    assert any(f"setpoints={units-1} " in line for line in accepted), accepted
    assert "Supersaturation:" not in log
    t={k:s("thermal_temperature",k) for k in [*rooms,*coils]}
    x={k:s("humidity_x",k) for k in [*rooms,*coils]}
    for k in ("L","O"):
        t[k]=[34.]*n; x[k]=[.015]*n
    field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    ratio=1. if balance=="mass" else 1.2
    flow=lambda edge: [ratio*v for v in s(field,edge)]
    m=[flow(e) for e in edges]
    h=lambda a,b: 1006.*a+(2500800.+1846.*a)*b
    vapor=lambda a,b: (2500800.+1846.*a)*b
    for i,(room,ac) in enumerate(zip(rooms,coils)):
        q=s("aircon_sensible_heat",ac)
        latent=s("aircon_latent_heat",ac)
        mi,ms=flow(f"{room}->{ac}"),flow(f"{ac}->{room}")
        heating=targets[i]==34.5
        prev,prev_x=targets[i],.015
        recovery_heat=np.zeros(n);recovery_water=np.zeros(n)
        if with_hrv:
            hx=f"H{i}";ex=hx+"_exhaust"
            supply,exhaust=flow(f"{hx}->{room}"),flow(f"{room}->{ex}")
            incoming,outgoing=flow(f"L->{hx}"),flow(f"{ex}->L")
            ts,te=s("thermal_temperature",hx),s("thermal_temperature",ex)
            xs,xe=s("humidity_x",hx),s("humidity_x",ex)
            supply,exhaust,incoming,outgoing=map(np.asarray,(supply,exhaust,incoming,outgoing))
            ts,te,xs,xe=map(np.asarray,(ts,te,xs,xe))
            tr,xr=np.asarray(t[room]),np.asarray(x[room])
            np.testing.assert_allclose(supply,incoming,atol=2e-8,rtol=0)
            np.testing.assert_allclose(exhaust,outgoing,atol=2e-8,rtol=0)
            np.testing.assert_allclose(supply,exhaust,atol=2e-8,rtol=0)
            small=np.minimum(supply,exhaust)
            eta_x=.6 if i%2==0 else 0.
            np.testing.assert_allclose(supply*(xs-.015),eta_x*small*(xr-.015),atol=1e-9,rtol=0)
            np.testing.assert_allclose(exhaust*(xr-xe),supply*(xs-.015),atol=1e-9,rtol=0)
            np.testing.assert_allclose(supply*(h(ts,xs)-h(34.,.015)),exhaust*(h(tr,xr)-h(te,xe)),atol=.003,rtol=0)
            recovery_water=supply*xs-exhaust*xr
            recovery_heat=supply*(h(ts,xs)-h(tr,xr))
        if i==units-1:
            assert all(abs(v)<.02 for v in q[3:5])
        for k in range(n):
            a,xi,sa,sx=t[room][k],x[room][k],t[ac][k],x[ac][k]
            left,right=chain[i],chain[i+2]
            assert abs(m[i][k]-m[i+1][k])<2e-6
            assert abs(mi[k]-ms[k])<2e-8
            assert -.02<=q[k]+latent[k]<=5400.02 and latent[k]>=-.02
            if ms[k]>1e-6:
                assert sx<=xi+1e-8
                sign=-1. if heating else 1.
                assert q[k]+latent[k]==pytest.approx(sign*ms[k]*(h(a,xi)-h(sa,sx)),abs=.03)
                if heating:
                    assert sx==pytest.approx(xi,abs=1e-8)
            water=(max(m[i][k],0.)*(x[left][k]-xi)+max(-m[i+1][k],0.)*(x[right][k]-xi)+
                   ms[k]*(sx-xi)+recovery_water[k])
            assert abs(60.*(xi-prev_x)/dt-water)<2e-8
            heat=(max(m[i][k],0.)*(h(t[left][k],x[left][k])-h(a,xi))+
                  max(-m[i+1][k],0.)*(h(t[right][k],x[right][k])-h(a,xi))+
                  ms[k]*(h(sa,sx)-h(a,xi))+130.*(34.-a)+recovery_heat[k])
            assert abs(3e5*(a-prev)/dt+60.*(vapor(a,xi)-vapor(prev,prev_x))/dt-heat)<.1
            prev,prev_x=a,xi
        if heating:
            assert max(abs(v) for v in latent)<.02
        else:
            assert max(latent)>1.
        assert t[room]==pytest.approx(ref("thermal_temperature",room),rel=0,abs=.004)
        assert x[room]==pytest.approx(ref("humidity_x",room),rel=0,abs=6e-7)
        assert q==pytest.approx(ref("aircon_sensible_heat",ac),rel=0,abs=1.)
        assert latent==pytest.approx(ref("aircon_latent_heat",ac),rel=0,abs=1.)


@pytest.mark.parametrize("dt", [60,3600])
@pytest.mark.parametrize("balance", ["mass","volume"])
@pytest.mark.parametrize("method", ["rh95","bf","coil_aoaf"])
@pytest.mark.parametrize("humid", [False,True])
def test_reduced_ptx_direct_cooling(solver_workdir, monkeypatch, dt, balance, method, humid):
    """The same forward dry/wet coil, reduced water row and room enthalpy balance."""
    from .test_hvac_onoff import _raw_hvac_onoff_case
    from .helpers import assert_artifact_no_nan_inf

    raw=_raw_two_room_opening_case()
    sim=raw["simulation"]
    n=6
    sim["index"].update(length=n,timestep=dt,end=(datetime(2000,1,1)+timedelta(seconds=(n-1)*dt)).isoformat())
    sim["ventilation_balance"]=balance
    sim["calc_flag"]["x"]=True
    sim["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    x0=.015 if humid else .004
    for node,t in zip(raw["nodes"],(34.,34.,26.,28.)):
        node.update(t=t,x=x0,calc_x=node["key"].startswith("room_"))
    for branch in raw["ventilation_branches"]:
        branch["area"]*=.01
    raw["thermal_branches"].append(dict(key="out_h->room_a",type="conductance",conductance=150.))
    raw["aircon"]=_raw_hvac_onoff_case()["aircon"]
    ac=raw["aircon"][0]
    ac.update(set="room_a",outside="out_h",pre_temp=26.,mode=["COOLING"]*n,vol=.1)
    ac["ac_spec"].update(latent_method=method,bf=.2,Af=.133,Ao=4.84)
    ac["ac_spec"]["Q"]["cooling"]["max"]=5.4

    def run(label):
        out,art=run_from_raw(raw_config=deepcopy(raw),run_id=label,tmp_base_dir=solver_workdir,
                             add_aircon=True,add_surface=False,add_moisture_capacity=False)
        assert_artifact_no_nan_inf(art,out)
        return lambda field,key: read_series(art,out,field,key),read_solver_log(art,out)

    monkeypatch.delenv("VTSIMNX_BETA_COUPLING",raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    ref,_=run("direct_cooling_reference")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
    s,log=run("direct_cooling_ptx")
    accepted=[line for line in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=1" in line]
    assert any("setpoints=1 " in line and "xEliminated=3 " in line for line in accepted), log[-12000:]
    assert "Supersaturation:" not in log
    a,b,sa=(s("thermal_temperature",k) for k in ("room_a","room_b","AC1"))
    x,y,sx=(s("humidity_x",k) for k in ("room_a","room_b","AC1"))
    q,latent=(s(f"aircon_{k}_heat","AC1") for k in ("sensible","latent"))
    field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
    ratio=1. if balance=="mass" else 1.2
    m1,m2,m3,mi,ms=[[ratio*v for v in s(field,k)] for k in
        ("out_h->room_a","room_a->room_b","room_b->out_l","room_a->AC1","AC1->room_a")]
    h=lambda t,z: 1006.*t+(2500800.+1846.*t)*z
    vap=lambda t,z: (2500800.+1846.*t)*z
    pa,pb,px,py=26.,28.,x0,x0
    for k in range(n):
        assert abs(m1[k]-m2[k])<2e-6 and abs(m2[k]-m3[k])<2e-6
        assert mi[k]==pytest.approx(ms[k],abs=2e-8)
        assert -.02<=q[k]+latent[k]<=5400.02 and latent[k]>=-.02
        if ms[k]>1e-6:
            assert sx[k]<=x[k]+1e-8
            assert q[k]+latent[k]==pytest.approx(ms[k]*(h(a[k],x[k])-h(sa[k],sx[k])),abs=.03)
            assert q[k]==pytest.approx(ms[k]*(1006.+1846.*(x[k]+sx[k])*.5)*(a[k]-sa[k]),abs=.03)
        wa=max(m1[k],0.)*(x0-x[k])+max(-m2[k],0.)*(y[k]-x[k])+ms[k]*(sx[k]-x[k])
        wb=max(m2[k],0.)*(x[k]-y[k])+max(-m3[k],0.)*(x0-y[k])
        assert abs(60.*(x[k]-px)/dt-wa)<2e-8
        assert abs(60.*(y[k]-py)/dt-wb)<2e-8
        qa=(max(m1[k],0.)*(h(34.,x0)-h(a[k],x[k]))+
            max(-m2[k],0.)*(h(b[k],y[k])-h(a[k],x[k]))+
            ms[k]*(h(sa[k],sx[k])-h(a[k],x[k]))+10.*(b[k]-a[k])+150.*(34.-a[k]))
        qb=max(m2[k],0.)*(h(a[k],x[k])-h(b[k],y[k]))+max(-m3[k],0.)*(h(34.,x0)-h(b[k],y[k]))+10.*(a[k]-b[k])
        assert abs(1e6*(a[k]-pa)/dt+60.*(vap(a[k],x[k])-vap(pa,px))/dt-qa)<.1
        assert abs(1e6*(b[k]-pb)/dt+60.*(vap(b[k],y[k])-vap(pb,py))/dt-qb)<.1
        pa,pb,px,py=a[k],b[k],x[k],y[k]
    if humid:
        assert max(latent)>1.
    else:
        assert max(abs(v) for v in latent)<.02
    for field,keys,atol in (("thermal_temperature",("room_a","room_b","AC1"),.003),
                           ("humidity_x",("room_a","room_b","AC1"),6e-7),
                           ("aircon_sensible_heat",("AC1",),1.),
                           ("aircon_latent_heat",("AC1",),1.)):
        for key in keys:
            assert s(field,key)==pytest.approx(ref(field,key),rel=0,abs=atol)


@pytest.mark.parametrize("operation", ["HEATING", "COOLING"])
def test_passive_moist_pt_duct_hrv_policy(solver_workdir, monkeypatch, operation):
    from tests_py.test_humidistat_fan_network import fan_case
    raw = fan_case(control="temperature_priority")
    sim = raw["simulation"]
    sim["index"].update(timestep=3600, end="2000-01-01T09:00:00")
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    cooling = operation == "COOLING"
    x = .018 if cooling else .005
    raw["nodes"][0].update(t=[33.,35.,36.,38.,39.,37.,34.,38.,35.,36.] if cooling
                          else [21.,19.,18.,15.,14.,17.,20.,15.,19.,18.], x=x)
    for node in raw["nodes"][1:]:
        node["x"] = x
    raw["nodes"][1].update(calc_p=False, thermal_mass=240000.)
    raw["nodes"][2]["v"] = 0.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"] = .06
    raw["aircon"][0]["mode"] = [operation]*9 + ["OFF"]
    raw["heat_recovery_vent"] = [{"key":"HRV","outdoor":"outside","room":"room","vol":.015,
                                  "recovery":"total","eta_t":.8,"eta_x":.6}]
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")

    def run(label):
        out, path = run_from_raw(raw_config=deepcopy(raw), run_id=label, tmp_base_dir=solver_workdir,
                                 add_aircon=True, add_surface=False, add_moisture_capacity=False)
        files = {p.name: p.read_bytes() for p in path.glob("*.f32.bin")}
        assert files
        return files, read_solver_log(path, out), lambda field,key:read_series(path,out,field,key)

    base, _, ref = run("base_duct_hrv")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_repeat")
    head, log, series = run("passive_pt_duct_hrv")
    # Heating and cooling share the noncondensing recovery rows.
    # Require an accepted trial and stable start/stop behavior; the detailed
    # four-port conservation ledger is covered in test_reduced_ptx_duct.
    assert any("accepted=1" in line and "recoveryRows=2 " in line
               for line in log.splitlines() if "[beta-coupling] newton_moist_coupled" in line)
    assert "Supersaturation:" not in log
    for field,tol in (("thermal_temperature",.05),("humidity_x",6e-7)):
        for key in ("room","return","supply","AC","HRV","HRV_exhaust"):
            assert series(field,key) == pytest.approx(ref(field,key),abs=tol,rel=0)
    for field in ("aircon_sensible_heat","aircon_latent_heat"):
        assert series(field,"AC") == pytest.approx(ref(field,"AC"),abs=5.,rel=0)
    assert series("aircon_power","AC")[-1] == 0.


@pytest.mark.parametrize("density", ["fixed", "moist"])
def test_ptx_bulk_condensation(solver_workdir, monkeypatch, density):
    """A wet provisional room must reach phase equilibrium before output."""
    from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa

    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = "mass"
    if density == "moist":
        sim.update(ventilation_density="moist", ventilation_opening_density="upwind")
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(t=24. if room else 10., x=.014 if room else .005, calc_x=room)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .001
    raw["thermal_branches"].append(dict(key="room_a->out_h", type="conductance", conductance=1000.))
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    monkeypatch.delenv("VTSIMNX_BETA_MOIST_PT", raising=False)
    monkeypatch.setenv("VTSIMNX_BETA_ROOM_CONDENSATION", "1")
    out, art = run_from_raw(raw_config=raw, run_id=f"bulk_{density}", tmp_base_dir=solver_workdir,
                            add_surface=False, add_moisture_capacity=False)
    log = read_solver_log(art, out)
    drains = {e["step"]-1: e["kg_s"] for e in out["metrics"]["room_condensation"] if e["room"] == "room_a"}
    assert drains and min(drains.values()) > 0.
    _assert_phase_ptx(log, drains)
    ta, tb = (read_series(art, out, "thermal_temperature", r) for r in ("room_a", "room_b"))
    xa = read_series(art, out, "humidity_x", "room_a")
    mi, mo = (read_series(art, out, "vent_mass_flow_rate", r) for r in ("out_h->room_a", "room_a->room_b"))
    t0, x0 = 24., .014
    for k, (t, x) in enumerate(zip(ta, xa)):
        assert vapor_pressure_from_humidity_ratio_pa(x) <= saturation_vapor_pressure_pa(t)
        drain = drains.get(k, 0.)
        assert mi[k] > 0. and abs(mi[k]-mo[k]) < 1e-6
        assert abs(60.*(x-x0)/3600. + mo[k]*x - mi[k]*.005 + drain) < 1e-8
        # Heat carried away by condensate is the liquid enthalpy.
        v, v0 = x*(2500800.+1846.*t), x0*(2500800.+1846.*t0)
        storage = (1e6*(t-t0) + 60.*(v-v0))/3600.
        adv = mi[k]*(1006.*(10.-t) + .005*(2500800.+1846.*10.) - v)
        assert abs(storage - adv + 1000.*(t-10.) + 10.*(t-tb[k]) + 4212.8*t*drain) < .01
        t0, x0 = t, x


@pytest.mark.parametrize("operation,weather", [("HEATING", (10., 32.)), ("COOLING", (32., 10.))])
def test_ptx_reverse_load_is_only_a_control_trial(solver_workdir, monkeypatch, operation, weather):
    """A reversal must release the room setpoint and solve the OFF balance."""
    from .test_hvac_onoff import _raw_hvac_onoff_case

    raw = _raw_two_room_opening_case()
    raw["simulation"]["calc_flag"]["x"] = True
    raw["simulation"]["coupling"] = dict(moisture_enabled=True, moist_enthalpy_enabled=True)
    for node in raw["nodes"]:
        room = node["key"].startswith("room_")
        node.update(calc_x=room, x=.004, t=22. if room else [weather[0]]*3 + [weather[1]]*3)
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["thermal_branches"].append(dict(key="out_h->room_a", type="conductance", conductance=80.))
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", mode=[operation]*6)

    def solve(mode):
        monkeypatch.setenv("VTSIMNX_BETA_COUPLING", mode)
        out, art = run_from_raw(raw_config=deepcopy(raw), run_id=f"reverse_{operation}_{mode}",
                                tmp_base_dir=solver_workdir, add_aircon=True, add_surface=False,
                                add_moisture_capacity=False)
        return (read_series(art, out, "thermal_temperature", "room_a"),
                read_series(art, out, "aircon_sensible_heat", "AC1"), read_solver_log(art, out))

    ref_t, ref_q, _ = solve("0")
    t, q, log = solve("newton_moist_coupled")
    assert "controlOnly=1" in log and "rejection=rac_opposite_load" not in log
    assert abs(q[2]) > 1. and max(map(abs, q[3:])) < .001
    assert (t[3]-22.) * (weather[1]-22.) > 0.
    assert t == pytest.approx(ref_t, abs=5e-5, rel=0.)
    assert q == pytest.approx(ref_q, abs=.01, rel=0.)
