"""Run and audit the standard-house Tokyo 2025 matrix (standard settings unless overridden).

Run from the weather directory with the repository and engine on PYTHONPATH:
python -m scripts.verify_tokyo_matrix /path/to/vtsimnx_solver results
python -m scripts.verify_tokyo_matrix /path/to/vtsimnx_solver wet --enthalpy
python -m scripts.verify_tokyo_matrix /path/to/vtsimnx_solver retry --enthalpy --min-speed

unmet_hours_by_unit lists zero-based evaluation hours with |unmet| > 0.1 K.
operation_by_unit separates zero output, power alone, and positive load.
Its load transitions and energies exclude warmup. Solver counters include it.
Use --enthalpy --heating-restart and/or --cycling for explicit duct trials.
Zero power and load alone do not establish why a unit stopped.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time
from unittest.mock import patch

import numpy as np

from app.builder import build_config
from examples import standard_house_05p as house
import vtsimnx as vt
from vtsimnx.utils.jsonable import to_jsonable

from .unmet_hours import hourly_operation, unmet_hours
from . import audit_room_condensation, audit_standard_hvac, audit_standard_rooms
from . import audit_surface_condensation, tokyo_annual


def prepare(weather, system, grade, scale):
    """Keep the 05p ventilation layout, using catalog envelopes and windows."""
    h = vt.standard_house
    key = f"foundation{grade}"

    def envelope(w):
        solar = h.compute_solar(w["直達日射量"], w["水平面拡散日射量"])
        types = h.bind_surface_types(h.surface_types[key], h.layers[key], solar=solar,
                                     nocturnal=h.compute_nocturnal(w["夜間放射量"]))
        return h.compose_surfaces(h.surface_rows[key], types), solar["日射熱取得量（水平上向き）"]

    with patch.object(vt, "read_hasp", return_value=weather.copy()), patch.object(house, "envelope", envelope):
        raw = house.build_input_data(Path("Tokyo"), gap_scale=scale)
    raw["simulation"]["index"].update(start="2025-01-01 00:00:00", end="2025-12-31 23:00:00")
    if system == "ac4":
        ground = [n for n in raw["nodes"] if n["key"] == "地下1m"]
        raw["nodes"] = to_jsonable(h.gap_nodes(
            weather["外気温"], weather["外気絶対湿度"]/1000,
            house.facade_pressures(weather), central_air=False)) + ground
        raw["ventilation_branches"] = to_jsonable(h.gap_network(scale, central_air=False))
        raw["heat_recovery_vent"] = []
        raw["aircon"] = to_jsonable(h.aircon["ac4"])
    elif system != "05p":
        raise ValueError(system)
    return build_config(raw, output_path=None)


def require_direct_ptx_steps(log, expected):
    """Prove every completed step ended in a physical PTX root and balance gate."""
    steps = 0
    last = ""
    final_balance = False
    markers = (" accepted=1 ", " direct=1 ", " controlOnly=0 ", " provisional=none ")
    with log.open() as lines:
        for line in lines:
            if "[beta-coupling]" in line:
                last = line
                final_balance = False
            if "最終状態整合" in line:
                final_balance = True
            if "タイムステップ終了" in line:
                if not final_balance or not all(marker in last for marker in markers):
                    raise ValueError(f"PTX final acceptance missing at step {steps+1}: {last}")
                steps += 1
                last = ""
                final_balance = False
    if steps != expected:
        raise ValueError(f"PTX completed log steps {steps}, expected {expected}")
    print("PTX_DIRECT_LOG_AUDIT", steps, flush=True)


def audit(model, output, *, require_direct_ptx=False):
    meta = json.loads(output.read_bytes())
    metrics = meta["metrics"]
    start = model["simulation"]["warmup"]["steps"]
    rooms = [n["key"] for n in model["nodes"] if n.get("v", 0) > 0
             and all(n.get(k) for k in ("calc_p", "calc_t", "calc_x"))]
    if len(rooms) != 13 or start != 408 or metrics["solve_timesteps"] != 9168:
        raise ValueError("Expected 13 rooms and 408 + 8760 complete steps")
    root = output.parent / meta["artifact_dir"]
    artifact = json.loads((root / "schema.json").read_bytes())
    schema = artifact["series"]

    def read(name, key):
        cols = schema[name.replace(".", "_")]["keys"]
        data = np.memmap(root / (name+".f32.bin"), "<f4", "r").reshape(-1, len(cols))
        series = data[start:, cols.index(key)].astype(float)
        if len(series) != 8760 or not np.isfinite(series).all():
            raise ValueError((name, key))
        return series

    def enthalpy(key):
        t = read("thermal.temperature", key)
        return 1006*t + (2500800 + 1846*t)*read("humidity.x", key)

    sim = model["simulation"]
    # The enthalpy path can run without automatic solver selection.
    # Keep mandatory metrics for the default matrix, and never report missing counts as zero.
    # Older outputs used the sensible default when the input omitted the key.
    moist = artifact.get("moist_enthalpy_enabled", sim.get("coupling", {}).get("moist_enthalpy_enabled", False))
    # Strict PTX explicitly verifies the direct method for every completed
    # step. Its automatic/legacy selector counter can legitimately be absent;
    # keep it absent, not a fabricated zero. Default legacy audit is unchanged.
    if require_direct_ptx:
        require_direct_ptx_steps(root / "solver.log", metrics["solve_timesteps"])
    auto = metrics.get("auto_hvac") if moist or require_direct_ptx else metrics["auto_hvac"]
    balances = list(audit_standard_rooms.audit(model, output, rooms))
    heat = np.stack([v[0] for _, v in balances])
    bulk = audit_room_condensation.audit(model, output)
    result = {
        "room_net_kWh": float(heat.sum() / 1000),
        "room_absolute_kWh": float(np.abs(heat).sum() / 1000),
        "balances": np.max([abs(v).max(axis=1) for _, v in balances], axis=0).tolist(),
        "hvac": audit_standard_hvac.audit(model, output),
        "surfaces": audit_surface_condensation.audit(model, output),
        "rh": max(n["peak_RH_pct"] for n in bulk["nodes"].values()),
        "supersat": sum(n["above_100_h"] for n in bulk["nodes"].values()),
        "bulk_error": bulk["max_heat_error_W"],
        "auto": auto["newton_accepted"] if auto is not None else None,
        "fallback": auto["fallback"] if auto is not None else None,
        "room_spread_K": float(np.ptp([read("thermal.temperature", k) for k in rooms], axis=0).max()),
        "humidity_spread": float(np.ptp([read("humidity.x", k) for k in rooms], axis=0).max()),
        "unmet_hours_by_unit": {},
        "operation_by_unit": {},
        "control_counts_with_warmup": {
            key: metrics.get(key) for key in ("coupled_iterations", "aircon_recalc_total")
        },
        "peak_unmet": 0., "peak_flow": 0., "coil_W": 0., "air_excess": 0, "unmet": 0,
    }
    for name in ("surface_condensation", "room_condensation", "surface_frost_unmodeled"):
        events = [e for e in metrics[name] if e["step"] > start]
        result[name] = [len(events), sum(e.get("kg_s", 0)*3600 for e in events),
                        sorted({e["room"] for e in events})]
    for unit in (n for n in model["nodes"] if n["type"] == "aircon"):
        key = unit["key"]
        edge, = [e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+key)]
        sensible = read("aircon.sensible_heat", key)
        latent = read("aircon.latent_heat", key)
        q = sensible + latent
        air = read("vent.mass_flow_rate", edge)*abs(enthalpy(key) - enthalpy(edge.split("->")[0]))
        unmet = abs(read("aircon.temperature_unmet", key))
        power = read("aircon.power", key)
        result["unmet_hours_by_unit"][key] = unmet_hours(unmet, power, sensible, latent)
        result["operation_by_unit"][key] = hourly_operation(unmet, power, sensible, latent)
        result["coil_W"] = max(result["coil_W"], float(abs(air-q)[q > 0].max(initial=0)))
        result["peak_unmet"] = max(result["peak_unmet"], float(unmet.max()))
        result["peak_flow"] = max(result["peak_flow"], float(abs(read("vent.flow_rate", edge)).max()))
        result["unmet"] += int((unmet > .1).sum())
        for code, mode in enumerate(("heating", "cooling"), 1):
            limit = result["hvac"]["equipment"][key][mode]["rating_W"]
            active = np.array(unit["mode"][start:]) == code
            result["air_excess"] += int((active & (air > limit + .03)).sum())
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("output", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--enthalpy", action="store_true",
                       help="Enable moist enthalpy without overriding solver tolerances")
    parser.add_argument("--min-speed", action="store_true",
                        help="Test the duct minimum-speed restart with --enthalpy")
    parser.add_argument("--heating-restart", action="store_true",
                        help="Test minimum-speed duct heating restart with --enthalpy")
    parser.add_argument("--cycling", action="store_true",
                        help="Test compressor duty below minimum continuous duct capacity")
    modes.add_argument("--moist", action="store_true",
                        help="Use the legacy verification settings (explicit enthalpy, relaxation 0.7 and humidity tolerance 1e-8)")
    args = parser.parse_args()
    if args.min_speed and not args.enthalpy:
        parser.error("--min-speed requires --enthalpy")
    if args.heating_restart and not args.enthalpy:
        parser.error("--heating-restart requires --enthalpy")
    solver = args.solver.resolve(strict=True)
    weather = tokyo_annual.weather()
    args.output.mkdir(parents=True, exist_ok=False)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if args.moist:
        env["VTSIMNX_BETA_ROOM_CONDENSATION"] = "1"
    if args.min_speed:
        env["VTSIMNX_BETA_DUCT_MIN_SPEED"] = "1"
    if args.heating_restart:
        env["VTSIMNX_BETA_DUCT_HEATING_RESTART"] = "1"
    if args.cycling:
        env["VTSIMNX_BETA_DUCT_CYCLING"] = "1"
    failed = []
    for grade in range(4, 8):
        for scale in (0, 0.5, 1, 2, 4, 8):
            for system in ("ac4", "05p"):
                name = f"{system}-{grade}-{scale}"
                print(name, flush=True)
                model = prepare(weather, system, grade, scale)
                with tempfile.TemporaryDirectory(dir=args.output) as tmp:
                    path = Path(tmp) / "input.json"
                    data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode("utf8")
                    row = {"base": hashlib.sha256(data).hexdigest()}
                    row["min_speed_trial"] = args.min_speed
                    row["heating_restart_trial"] = args.heating_restart
                    row["cycling_trial"] = args.cycling
                    if args.enthalpy:
                        model["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
                        data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode("utf8")
                    if args.moist:
                        sim = model["simulation"]
                        sim.setdefault("coupling", {}).update(
                            moist_enthalpy_enabled=True, temperature_relaxation=0.7)
                        sim["tolerance"]["coupling_humidity"] = 1e-8
                        data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode("utf8")
                    path.write_bytes(data)
                    row["input"] = hashlib.sha256(data).hexdigest()
                    del data
                    start = time.monotonic()
                    proc = subprocess.run([solver, "input.json", "out.json"], cwd=tmp, env=env)
                    out = Path(tmp) / "out.json"
                    meta = json.loads(out.read_bytes()) if out.exists() else {}
                    row["seconds"] = time.monotonic() - start
                    if proc.returncode or meta.get("status") != "ok":
                        row.update(status="error", error=meta.get("error", str(proc.returncode)))
                        failed.append(name)
                    else:
                        row.update(status="ok", **audit(model, out))
                    (args.output / (name+".json")).write_text(
                        json.dumps(row, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
    if failed:
        raise SystemExit(f"Solver failures: {failed}")


if __name__ == "__main__":
    main()
