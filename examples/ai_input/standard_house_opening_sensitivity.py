"""72-hour synthetic standard-house opening sensitivity (not measured weather).
Individual AC (default) or central AC with total heat recovery ventilation.
Run from the repository root with the local extra and solver prepared:
PYTHONPATH=.:engine python examples/ai_input/standard_house_opening_sensitivity.py output_dir
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import shutil
from pathlib import Path
import subprocess
import sys
from unittest.mock import patch

import numpy as np
import pandas as pd

import vtsimnx as vt
from app.schemas.config import prepare_raw_config
from app.solver_artifacts import resolve_artifact_path
from examples import standard_house_05p as house
from scripts.audit_standard_rooms import audit as audit_room_balances
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa
from vtsimnx.utils.jsonable import to_jsonable

STEPS = 72
OPENING = "LD->台所"


def synthetic_weather():
    index = pd.date_range("2026-01-01", periods=8760, freq="h")
    h = np.arange(8760) % 24
    return pd.DataFrame({
        "外気温": 5 + 4 * np.sin((h - 8) * np.pi / 12),
        "外気絶対湿度": np.full(8760, 3.0),
        "直達日射量": np.maximum(0, 300 * np.sin((h - 6) * np.pi / 12)),
        "水平面拡散日射量": np.maximum(0, 70 * np.sin((h - 6) * np.pi / 12)),
        "夜間放射量": np.full(8760, 45.0),
        "風速": np.full(8760, 2.0),
        "風向": np.full(8760, 16),
    }, index=index)


def truncate(value):
    if isinstance(value, dict):
        return {k: truncate(v) for k, v in value.items()}
    if isinstance(value, list):
        return [truncate(v) for v in (value[:STEPS] if len(value) == 8760 else value)]
    return value


def base_model(system):
    weather = synthetic_weather()
    h = vt.standard_house
    with patch.object(vt, "read_hasp", return_value=weather.copy()):
        raw = house.build_input_data(Path("synthetic"))
    if system == "individual":
        ground = [n for n in raw["nodes"] if n["key"] == "地下1m"]
        raw["nodes"] = to_jsonable(h.gap_nodes(
            weather["外気温"], weather["外気絶対湿度"]/1000,
            house.facade_pressures(weather), central_air=False)) + ground
        raw["ventilation_branches"] = to_jsonable(h.gap_network(1, central_air=False))
        raw["heat_recovery_vent"] = []
        raw["aircon"] = to_jsonable(h.aircon["ac4"])
    elif system != "central":
        raise ValueError(f"Unknown system: {system}")
    raw = truncate(raw)
    raw["simulation"].pop("warmup", None)
    raw["simulation"]["index"].update(end="2026-01-03 23:00:00", length=STEPS)
    # Catalog layer labels are metadata, not a RawSimConfig field. Preserve
    # every stripped-field warning separately and refuse any other unknown key.
    clean, _, detail = prepare_raw_config(raw, unknown_keys="strip")
    if any(d["field"] != "key" or d["path"][0] != "surfaces" or "layers" not in d["path"] for d in detail):
        raise ValueError(f"Unexpected unknown fields: {detail}")
    prepare_raw_config(clean, unknown_keys="error")
    return clean, detail


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False, indent=2), encoding="utf-8")


def changed_opening(model, area):
    result = copy.deepcopy(model)
    branch, = (b for b in result["ventilation_branches"] if b["key"] == OPENING)
    assert branch.get("type", "simple_opening") == "simple_opening" and branch["area"] == 2 and branch["alpha"] == .65
    branch["area"] = area
    return result


def run_cli(directory, model):
    directory.mkdir()
    raw = directory/"raw.json"
    save(raw, model)
    for mode, output in (("--validate-only", "checked.json"), ("--build-only", "built.json"), (None, "run.json")):
        args = [sys.executable, "-m", "app.cli", str(raw), "--unknown-keys", "error", "--output", str(directory/output)]
        if mode is not None:
            args.append(mode)
        subprocess.run(args, check=True)
    checked = json.loads((directory/"checked.json").read_text())
    built = json.loads((directory/"built.json").read_text())
    result = json.loads((directory/"run.json").read_text())["result"]
    assert checked["ok"] and built["ok"] and result["status"] == "ok"
    assert result["metrics"]["solve_timesteps"] == STEPS
    source = resolve_artifact_path(result["artifact_dir"])
    assert source is not None
    shutil.copytree(source, directory/"artifact")
    # Keep a self-contained solver result referring to the copied artifacts.
    save(directory/"solver_result.json", dict(result, artifact_dir="artifact"))
    return built["config"]


def summarize(model, root):
    schema = json.loads((root/"schema.json").read_text())["series"]
    def series(field):
        keys = schema[field.replace(".", "_")]["keys"]
        data = np.fromfile(root/(field+".f32.bin"), dtype="<f4").reshape(STEPS, len(keys))
        assert np.isfinite(data).all()
        return dict(zip(keys, data.T))
    temp, humidity = series("thermal.temperature"), series("humidity.x")
    q = series("vent.flow_rate")[OPENING]
    mass = series("vent.mass_flow_rate")
    rooms = {}
    for key in ("LD", "台所", "和室", "寝室", "子供室1", "子供室2"):
        t, x = temp[key].astype(float), humidity[key].astype(float)
        rh = 100 * (101325*x/(.622+x))/saturation_vapor_pressure_pa(t)
        assert np.all(x >= 0) and np.all(rh <= 100.0 + 1e-6)
        net = np.zeros(STEPS)
        for b in model["ventilation_branches"]:
            sign = int(b["target"] == key) - int(b["source"] == key)
            if sign:
                net += sign * mass[b["key"]].astype(float)
        residual = float(np.max(np.abs(net)))
        assert residual <= 1e-6, (key, residual)
        rooms[key] = {"mean_temperature_C": float(t.mean()), "mean_RH_pct": float(rh.mean()), "mass_residual_kg_s": residual}
    # The first output has no preceding artifact state. Reuse the same
    # annual ledger on hours 2–72, without changing the simulation or tolerances.
    for key, balances in audit_room_balances(model, root.parent/"solver_result.json", rooms, start=1):
        heat, water, air = np.abs(balances).max(axis=1)
        assert heat <= .01 and water <= 1e-8 and air <= 1e-6, (key, heat, water, air)
        rooms[key].update(heat_residual_W=float(heat), water_residual_kg_s=float(water))
    power = series("aircon.power")
    assert power and all(np.all(v >= 0) for v in power.values())
    return {
        "rooms": rooms,
        "mean_absolute_opening_flow_m3_s": float(np.mean(np.abs(q))),
        "flow_A_to_B_m3": float(np.maximum(q, 0).sum(dtype=float)*3600),
        "flow_B_to_A_m3": float(np.maximum(-q, 0).sum(dtype=float)*3600),
        "electricity_kWh": float(sum(v.sum(dtype=float) for v in power.values())/1000),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--system", choices=("individual", "central"), default="individual")
    args = parser.parse_args()
    target = args.output.resolve()
    target.mkdir(parents=True, exist_ok=False)
    base, warnings = base_model(args.system)
    changed = changed_opening(base, .50)
    # The counterfactual has exactly one changed input field.
    peers = copy.deepcopy(changed)
    altered, = (b for b in peers["ventilation_branches"] if b["key"] == OPENING)
    altered["area"] = 2
    assert peers == base
    save(target/"assumptions.json", {"weather": "synthetic periodic January forcing (not observation)",
         "duration_h": STEPS, "warmup": False, "system": args.system, "opening": OPENING, "catalog_metadata_warnings": warnings})
    a = run_cli(target/"base", base)
    b = run_cli(target/"area_050", changed)
    expanded = copy.deepcopy(b)
    edge, = (v for v in expanded["ventilation_branches"] if v["key"] == OPENING)
    edge["area"] = 2
    assert expanded == a, "Expanded input differs outside intended opening area"
    summary = {"base": summarize(a,target/"base"/"artifact"), "area_050": summarize(b,target/"area_050"/"artifact")}
    for key, directory in (("base","base"),("area_050","area_050")):
        summary[key]["input_sha256"] = hashlib.sha256((target/directory/"raw.json").read_bytes()).hexdigest()
    save(target/"summary.json", summary)
    print(json.dumps(summary, ensure_ascii=False))


if __name__ == "__main__":
    main()
