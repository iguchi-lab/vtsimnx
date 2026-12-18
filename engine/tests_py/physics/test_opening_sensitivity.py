"""Reproducible LD/kitchen opening sensitivity on synthetic winter weather (#290)."""
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

import app.solver_runner as sr
from app.main import app
from tools.compare_solvers import synthetic_weather, window
from vtsimnx import standard_house as house
import vtsimnx as vt
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa
from vtsimnx.utils.jsonable import to_jsonable
from .conftest import requires_solver
from .helpers import read_series, read_series_matrix


def winter_house(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[3] / "examples"))
    import standard_house_05p as central

    weather = synthetic_weather()
    monkeypatch.setattr(vt, "read_hasp", lambda _: weather.copy())
    raw = central.build_input_data(Path("synthetic"))
    ground = [node for node in raw["nodes"] if node["key"] == "地下1m"]
    raw["nodes"] = to_jsonable(house.gap_nodes(
        weather["外気温"], weather["外気絶対湿度"] / 1000,
        central.facade_pressures(weather), central_air=False)) + ground
    raw["ventilation_branches"] = to_jsonable(house.gap_network(1, central_air=False))
    raw["heat_recovery_vent"] = []
    raw["aircon"] = to_jsonable(house.aircon["ac4"])
    # Material layer labels are metadata outside the strict API schema.
    for surface in raw["surfaces"]:
        for layer in surface.get("layers", []):
            layer.pop("key", None)
    raw["simulation"].setdefault("calc_flag", {})["p"] = True
    # Resolve the upwind temperature at the precision needed for the
    # independent density check. This affects the test input only.
    raw["simulation"]["tolerance"].update(convergence=1e-5, thermal=1e-5)
    return window(raw, 24, 72)


@pytest.mark.physics
@requires_solver
def test_opening_sensitivity(monkeypatch, solver_workdir, capsys, caplog):
    caplog.set_level("WARNING")
    for key in list(os.environ):
        if key.startswith("VTSIMNX_BETA_"):
            monkeypatch.delenv(key)
    raw = winter_house(monkeypatch)
    target = "LD->台所"
    configs = []
    with TestClient(app) as client:
        for area in (2., .5):
            case = deepcopy(raw)
            branch, = [b for b in case["ventilation_branches"] if b["key"] == target]
            assert branch["area"] == 2. and branch["alpha"] == .65
            branch["area"] = area
            request = {"config": case, "unknown_keys": "error"}
            for endpoint in ("/validate", "/build"):
                response = client.post(endpoint, json=request)
                assert response.status_code == 200, response.text[:600]
                body = response.json()
                assert body["ok"], sorted({i["message"] for i in body["issues"]})[:15]
            configs.append(body["config"])

    def indexed(cfg):
        branches = cfg["ventilation_branches"]
        by_key = {b["key"]: b for b in branches}
        assert len(by_key) == len(branches)
        return by_key

    original, changed = map(indexed, configs)
    assert original.keys() == changed.keys()
    assert [k for k in original if original[k] != changed[k]] == [target]
    assert original[target]["source"] == "LD" and original[target]["target"] == "台所"
    assert original[target]["area"] == 2.
    assert changed[target] == dict(original[target], area=.5)

    def simulate(config, name, mode):
        with monkeypatch.context() as env:
            env.setenv("VTSIMNX_BETA_COUPLING", mode)
            out = sr.run_solver(deepcopy(config), run_id=name, write_manifest=False)
        assert out.get("status") == "ok", out.get("error")
        art = sr.resolve_artifact_path(str(out["artifact_dir"])) or solver_workdir / "work" / out["artifact_dir"]

        def series(field, key):
            return np.asarray(read_series(art, out, field, key), dtype=float)

        data = []
        for room in ("LD", "台所"):
            temp = series("thermal_temperature", room)
            x = series("humidity_x", room)
            rh = 100 * vapor_pressure_from_humidity_ratio_pa(x) / saturation_vapor_pressure_pa(temp)
            data.extend([temp, rh])
        flow = series("vent_flow_rate", target)
        branches = indexed(config)
        ids, rows = read_series_matrix(art, out, "vent_mass_flow_rate")
        mass = np.asarray(rows, dtype=float)
        residuals = []
        for room in ("LD", "台所"):
            signs = [(branches[k]["target"] == room) - (branches[k]["source"] == room)
                     for k in ids]
            assert any(signs)
            residuals.append(float(abs(mass @ signs).max()))
        # Invert the opening equation before comparing small differences
        # of two independently rounded float32 nodal pressures.
        p_ld, p_k = (series("vent_pressure", k) for k in ("LD", "台所"))
        rho = 101325. / (287.055 * (273.15 + np.where(flow >= 0, data[0], data[2])))
        opening = branches[target]
        effective = opening["alpha"] * opening["area"]
        implied = .5 * rho * flow * abs(flow) / effective**2
        rounding = np.finfo(np.float32).eps * (abs(p_ld) + abs(p_k))
        with capsys.disabled():
            print("balance", name, residuals, float(abs(p_ld-p_k).mean()),
                  float(abs(implied).mean()), float(abs(p_ld-p_k-implied).max()),
                  float(abs(mass[:, ids.index(target)] - rho * flow).max()), flush=True)
        assert max(residuals) < 2e-6
        np.testing.assert_allclose(mass[:, ids.index(target)], rho * flow, atol=2e-8, rtol=2e-6)
        assert np.all(abs(p_ld-p_k-implied) <= rounding + 2e-9)
        keys, power = read_series_matrix(art, out, "aircon_power")
        assert len(keys) == 4 and np.min(power) >= 0.
        watts = np.sum(power, axis=1)
        values = np.stack([*data, flow, watts])
        assert values.shape == (6, 72) and np.isfinite(values).all()
        with capsys.disabled():
            print("opening", name, config["simulation"]["index"], len(original),
                  hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest(),
                  [float(v.mean()) for v in data], float(np.maximum(flow, 0).sum()*3600),
                  float(np.maximum(-flow, 0).sum()*3600), float(abs(flow).mean()*3600),
                  float(watts.sum()/1000), out.get("metrics", {}).get("auto_hvac", {}).get("by_state"),
                  flush=True)
        return values

    for i, cfg in enumerate(configs):
        reference = simulate(cfg, f"opening_{i}", "sequential_hvac")
        auto = simulate(cfg, f"auto_{i}", "auto_hvac")
        np.testing.assert_allclose(auto[:4], reference[:4], rtol=0, atol=.002)
        np.testing.assert_allclose(auto[4], reference[4], rtol=0, atol=2e-6)
        np.testing.assert_allclose(auto[5], reference[5], rtol=0, atol=.1)
