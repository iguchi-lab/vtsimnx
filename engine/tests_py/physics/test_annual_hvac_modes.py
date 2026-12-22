"""Annual HVAC rollout checks on AC4, with and without a pressure loop (#320)."""
import hashlib
import json
import os
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

import app.solver_runner as sr
from app.builder import build_config
from tools.rac_criepi_standard_house import AC_SET_ROOMS, SOURCE, load_standard_house_source
from .conftest import requires_solver
from .helpers import read_series_matrix


@pytest.mark.physics
@requires_solver
@pytest.mark.parametrize("rooms", [(), ("LD",), AC_SET_ROOMS])
def test_annual_ac4_modes(monkeypatch, solver_workdir, capsys, rooms):
    pressure = bool(rooms)
    raw = load_standard_house_source()
    if pressure:
        # Controlled sensitivity case, not the Tokyo research gap network.
        nodes = {node["key"]: node for node in raw["nodes"]}
        for room in rooms:
            nodes[room].update(calc_p=True, p=0.)
        wind = np.where(np.arange(8760) % 24 < 12, 2., -2.)
        for label, sign in (("windA", 1), ("windB", -1)):
            raw["nodes"].append(dict(key=label, t=nodes["外部"]["t"], p=(sign*wind).tolist()))
            end = rooms[0] if sign > 0 else rooms[-1]
            raw["ventilation_branches"].append(dict(key=label+"->"+end, a=25./3600, n=1.5))
        if len(rooms) > 1:
            raw["simulation"]["ventilation_balance"] = "mass"
            for left, right in zip(rooms, rooms[1:]):
                raw["ventilation_branches"].append(
                    dict(key=left+"->"+right+" || transfer", a=50./3600, n=1.5))
        raw["simulation"].setdefault("calc_flag", {})["p"] = True
    config = build_config(deepcopy(raw), output_path=None)
    config["simulation"].setdefault("log", {})["verbosity"] = 0
    assert raw["simulation"]["index"]["timestep"] == 3600
    units = {u["key"]: u for u in raw["aircon"]}
    assert len(units) == 4
    for key in list(os.environ):
        if key.startswith("VTSIMNX_BETA_"):
            monkeypatch.delenv(key)

    def report(**values):
        with capsys.disabled():
            print("annual-ac4", json.dumps(values, sort_keys=True), flush=True)

    case_hash = hashlib.sha256(json.dumps(raw, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    report(input_sha256=case_hash, source=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
           solver=hashlib.sha256(Path(sr.SOLVER_EXE).read_bytes()).hexdigest(),
           models=[u.get("model") for u in units.values()],
           pressure_rooms=rooms)

    def run(name, mode=None, constraints=False):
        with monkeypatch.context() as env:
            if mode:
                env.setenv("VTSIMNX_BETA_COUPLING", mode)
            if constraints:
                env.setenv("VTSIMNX_BETA_HVAC_CONSTRAINTS", "1")
            out = sr.run_solver(deepcopy(config), run_id=name, write_manifest=False)
        assert out.get("status") == "ok", out.get("error") or out.get("error_code")
        art = sr.resolve_artifact_path(str(out["artifact_dir"]))

        if art is None:
            art = solver_workdir / "work" / out["artifact_dir"]

        def read(field):
            keys, rows = read_series_matrix(art, out, "aircon_" + field)
            data = np.asarray(rows, dtype=float)[:, [keys.index(k) for k in units]]
            assert data.shape == (8760, 4) and np.isfinite(data).all()
            return data

        q, latent, power, unmet = map(read, ("sensible_heat", "latent_heat", "power", "temperature_unmet"))
        assert np.all(power >= 0.)
        modes = np.column_stack([u["mode"] for u in units.values()])
        assert modes.shape == power.shape
        heat = np.isin(modes.astype(str), ["1", "HEATING"])
        cool = np.isin(modes.astype(str), ["2", "COOLING"])
        assert heat.any() and cool.any()
        assert np.all((q + latent)[~(heat | cool)] == 0.)
        stats = out.get("metrics", {}).get("auto_hvac", {})
        if mode == "auto_hvac":
            assert stats["steps"] == 8760
            assert stats["newton_attempted"] == stats["newton_accepted"] + stats["fallback"]
            assert sum(sum(row.values()) for row in stats["by_state"].values()) == 8760
            report(case=name, decisions=stats["by_state"])
        report(case=name, pressure_rooms=rooms, heating_kWh=abs(q[heat]).sum()/1000,
               cooling_kWh=(abs(q[cool])+abs(latent[cool])).sum()/1000,
               power_kWh=power.sum()/1000, max_unmet_K=abs(unmet).max(),
               unmet_unit_hours=int((abs(unmet) > .1).sum()),
               newton=stats.get("newton_accepted"), fallback=stats.get("fallback"))
        if pressure:
            if mode == "auto_hvac":
                # Idle acceptances alone do not exercise HVAC selection.
                for state in ("single", "multiple"):
                    assert stats["by_state"][state]["accepted"] > 0
                # Pressure and temperature are solved together independent
                # of the legacy switch. Do not count an attempted legacy
                # branch as proof of a binding physical equipment ceiling.
                assert stats["fallback"] == 0
                assert stats["newton_accepted"] == 8760
                if constraints:
                    total = q + latent
                    nodes = {n["key"]: n for n in config["nodes"]}
                    ratings = np.array([
                        [1000.*nodes[key]["ac_spec"]["Q"][m].get(
                            "max", nodes[key]["ac_spec"]["Q"][m]["rtd"])
                         for key in units] for m in ("heating", "cooling")
                    ])
                    assert np.all(total >= 0.)
                    assert np.all(total[heat] <= np.broadcast_to(ratings[0], total.shape)[heat] + .001)
                    assert np.all(total[cool] <= np.broadcast_to(ratings[1], total.shape)[cool] + .001)
                    # Exercise a physically constrained single-unit heating
                    # hour, not an idle acceptance or an old dispatch count.
                    active = np.count_nonzero(total > .001, axis=1)
                    binding = heat & (total >= ratings[0] - .011) & (abs(unmet) > .001)
                    assert np.any(binding & (active == 1)[:, None])
                    cop = read("cop")
                    np.testing.assert_allclose((power*cop)[total > 0.], total[total > 0.],
                                               rtol=0, atol=.02)
            keys, rows = read_series_matrix(art, out, "vent_flow_rate")
            wind_flow = np.asarray(rows)[:, keys.index("windA->LD")]
            assert -.03 < wind_flow.min() < 0. < wind_flow.max() < .03
            assert np.all(wind_flow * wind > 0.)
            if len(rooms) > 1:
                branches = {b["key"]: b for b in config["ventilation_branches"]}
                ids, rows = read_series_matrix(art, out, "vent_mass_flow_rate")
                mass = np.asarray(rows)
                residuals = []
                for room in rooms:
                    signs = [(branches[k]["target"] == room) - (branches[k]["source"] == room)
                             for k in ids]
                    assert any(signs)
                    residuals.append(float(abs(mass @ signs).max()))
                report(case=name, max_residual_kg_s=residuals)
                assert max(residuals) < 2e-6
                for left, right in zip(rooms, rooms[1:]):
                    # The builder normalizes branch labels. Use physical endpoints.
                    cols = [i for i, k in enumerate(ids) if branches[k]["source"] == left
                            and branches[k]["target"] == right and branches[k].get("type") == "gap"]
                    assert len(cols) == 1, (left, right, cols)
                    transfer = mass[:, cols[0]]
                    assert np.all(transfer * wind > 0.)
            report(case=name, flow_range_m3s=[wind_flow.min(), wind_flow.max()])
        return np.stack([q, latent, power, unmet])

    baseline = run("default")
    sequential = run("sequential", "sequential_hvac")
    automatic = run("auto", "auto_hvac")
    limited = run("limited", "auto_hvac", True)
    sequential_limited = run("sequential_limited", "sequential_hvac", True)

    def compare(ref, candidate, comparison):
        gap = abs(candidate - ref)
        report(comparison=comparison, max_gap=gap.max(axis=(1, 2)).tolist(),
               power_delta_kWh=float((candidate[2] - ref[2]).sum()/1000))
        if pressure:
            np.testing.assert_allclose(candidate[:3], ref[:3], rtol=0, atol=.1)
            np.testing.assert_allclose(candidate[3], ref[3], rtol=0, atol=.001)
        else:
            np.testing.assert_array_equal(candidate, ref)

    # CRIEPI with no new constraints has the same load definition here.
    compare(baseline, sequential, "default-vs-sequential")
    compare(sequential, automatic, "solver")
    compare(sequential_limited, limited, "solver-with-limits")
    np.testing.assert_array_equal(abs(limited[3]) > .1, abs(sequential_limited[3]) > .1)
    changed = np.argwhere((abs(baseline[3]) > .1) != (abs(limited[3]) > .1))
    for hour, unit in changed[:10]:
        report(hour=int(hour)+1, unit=list(units)[unit], pressure_rooms=rooms,
               default_values=baseline[:, hour, unit].tolist(),
               constrained_values=limited[:, hour, unit].tolist())
