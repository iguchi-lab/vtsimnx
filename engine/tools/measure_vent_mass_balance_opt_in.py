#!/usr/bin/env python3
"""Check simulation.ventilation_balance (#155 stage 3) on engine/app/test_json.

1. Default path: every artifact series of the unchanged solver and of the new solver,
   with the key absent and with "volume", must be bit-identical.
2. "mass" (and "mass" + opening density "rho0"): every input must be accepted; failures
   report the first rejected timestep.
3. multinode_236_year: outdoor inflow and sensible advection heat of the mass solution,
   compared with stage 2 A (S0 = volume / rho0, S2 = mass / rho(T_upwind)).

    python3 engine/tools/measure_vent_mass_balance_opt_in.py --base-solver /tmp/solver_main \
        --solver engine/build/vtsimnx_solver --output docs/records/validation/vent_mass_balance_opt_in_2026-12-14.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
sys.path.insert(0, str(ENGINE))
from app.builder import build_config  # noqa: E402

TEST_JSON = ENGINE / "app" / "test_json"
P_STD, R_DRY, RHO0, CP = 101325.0, 287.055, 1.2, 1005.0
MASS_YEAR_TOLERANCE = 1e-11
WITH_RHO0 = ("multinode_236_year", "onenode_239_year", "onenode_fan_236_year", "multinode_236_fan500",
             "onenode_236_fan500", "neutral_open")


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


# 記録の計測は同梱サンプルの ε_v=1e-12 で行った。サンプルは既定 mass で通るよう 1e-11 に
# 変えたので（#229 の追補）、記録を再現するときは 1e-12 に戻す。
RECORDED_YEAR_VENT_TOLERANCE = 1e-12
YEAR_SAMPLES = ("multinode_236_year", "onenode_239_year", "onenode_fan_236_year")


def load_raw(path: Path):
    if path.name.endswith(".gz"):
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return json.load(stream)
    return json.loads(path.read_text(encoding="utf-8"))


def run(solver: Path, cfg: dict, work: Path, name: str) -> dict:
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "in.json").write_text(json.dumps(cfg), encoding="utf-8")
    subprocess.run([str(solver), str(d / "in.json"), str(d / "out.json")], cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False)
    out = json.loads((d / "out.json").read_text(encoding="utf-8"))
    art = next(d.glob("artifacts*"))
    return {"out": out, "art": art}


def bins(art: Path) -> dict[str, str]:
    return {p.name: sha256(p.read_bytes()) for p in sorted(art.glob("*.f32.bin"))}


def steps_done(art: Path) -> int | None:
    schema = json.loads((art / "schema.json").read_text(encoding="utf-8"))
    width = len(schema["series"]["vent_flow_rate"]["keys"])
    size = (art / "vent.flow_rate.f32.bin").stat().st_size
    return size // (4 * width) if width else None


def series(art: Path, out: dict, name: str):
    schema = json.loads((art / "schema.json").read_text(encoding="utf-8"))
    keys = schema["series"][name]["keys"]
    data = np.fromfile(art / out["result_files"][name], dtype="<f4").astype(float)
    return keys, data.reshape(-1, len(keys))


def density(t):
    return P_STD / (R_DRY * (np.asarray(t, dtype=float) + 273.15))


def advection_metrics(cfg: dict, art: Path, out: dict, mass: bool) -> dict:
    """Sensible advection heat into calc_p nodes (difference form) and outdoor inflow, as stage 2 A."""
    length = cfg["simulation"]["index"]["length"]
    nodes = {n["key"]: n for n in cfg["nodes"]}

    def temp(key):
        t = nodes[key].get("t", 20.0)
        return np.asarray(t, float) if isinstance(t, list) else np.full(length, float(t))

    calc = {k: bool(n.get("calc_p", False)) for k, n in nodes.items()}
    branches = {b.get("unique_id", b["key"]): b for b in cfg["ventilation_branches"]}
    keys, q_all = series(art, out, "vent_flow_rate")
    heat = np.zeros(length)
    inflow = np.zeros(length)
    for j, key in enumerate(keys):
        b = branches.get(key) or branches[key + "_000"]
        q = q_all[:, j]
        forward = q >= 0
        t_up = np.where(forward, temp(b["source"]), temp(b["target"]))
        t_dn = np.where(forward, temp(b["target"]), temp(b["source"]))
        into_calc = np.where(forward, calc[b["target"]], calc[b["source"]])
        from_boundary = np.where(forward, not calc[b["source"]], not calc[b["target"]])
        rho = density(t_up) if mass else RHO0
        heat += np.where(into_calc, rho * CP * np.abs(q) * (t_up - t_dn), 0.0)
        inflow += np.where(into_calc & from_boundary, np.abs(q), 0.0)
    outdoor = next(k for k in nodes if not calc[k] and isinstance(nodes[k].get("t"), list))
    room = next(k for k in nodes if calc[k])
    warm = temp(room) > temp(outdoor)
    result = {}
    for label, mask in (("room_warmer_than_outdoor", warm), ("room_cooler_than_outdoor", ~warm)):
        result[label] = {"hours": int(mask.sum()), "advection_heat_kwh": float(heat[mask].sum() / 1000.0),
                         "outdoor_inflow_m3": float(inflow[mask].sum() * 3600.0)}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base-solver", type=Path, required=True, help="solver built from main (before stage 3)")
    parser.add_argument("--solver", type=Path, required=True, help="solver with ventilation_balance")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 4)
    args = parser.parse_args()
    args.base_solver = args.base_solver.resolve()
    args.solver = args.solver.resolve()

    cases = {}
    for path in sorted(TEST_JSON.iterdir()):
        raw = load_raw(path)
        name = path.name.replace(".json.gz", "").replace(".json", "")
        if name in YEAR_SAMPLES:
            raw["simulation"]["tolerance"]["ventilation"] = RECORDED_YEAR_VENT_TOLERANCE
        cfg = build_config(raw, output_path=None)
        cfg["simulation"].setdefault("log", {})["verbosity"] = 0
        cases[path.name.replace(".json.gz", "").replace(".json", "")] = cfg

    plans = []
    for name, cfg in cases.items():
        plans.append((name, "base", args.base_solver, cfg))
        plans.append((name, "default", args.solver, cfg))
        for label, keys in (("volume", {"ventilation_balance": "volume"}),
                            ("mass", {"ventilation_balance": "mass"}),
                            ("mass_rho0", {"ventilation_balance": "mass", "ventilation_opening_density": "rho0"})):
            if label == "mass_rho0" and name not in WITH_RHO0:
                continue
            variant = copy.deepcopy(cfg)
            variant["simulation"].update(keys)
            plans.append((name, label, args.solver, variant))
    for label, opening in (("mass_tol1e-11", None), ("mass_rho0_tol1e-11", "rho0")):
        variant = copy.deepcopy(cases["multinode_236_year"])
        variant["simulation"]["ventilation_balance"] = "mass"
        if opening:
            variant["simulation"]["ventilation_opening_density"] = opening
        variant["simulation"]["tolerance"]["ventilation"] = MASS_YEAR_TOLERANCE
        plans.append(("multinode_236_year", label, args.solver, variant))

    with tempfile.TemporaryDirectory(prefix="vent155s3_") as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            done = list(pool.map(lambda p: (p, run(p[2], p[3], work, f"{p[0]}__{p[1]}")), plans))
        runs = {(p[0], p[1]): (p[3], r) for p, r in done}

        identity = []
        mass_runs = []
        for name, cfg in cases.items():
            base = bins(runs[(name, "base")][1]["art"])
            row = {"case": name, "input_sha256": sha256(json.dumps(cfg, sort_keys=True).encode()),
                   "series_files": len(base)}
            for label in ("default", "volume"):
                other = runs[(name, label)][1]
                row[f"{label}_identical"] = bins(other["art"]) == base and \
                    other["out"]["result_files"] == runs[(name, "base")][1]["out"]["result_files"]
            identity.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
        for (name, label), (cfg, r) in sorted(runs.items()):
            if not label.startswith("mass"):
                continue
            row = {"case": name, "variant": label, "status": r["out"]["status"],
                   "ventilation_tolerance": cfg["simulation"]["tolerance"]["ventilation"],
                   "length": cfg["simulation"]["index"]["length"],
                   "mass_flow_series": "vent_mass_flow_rate" in r["out"].get("result_files", {})}
            if row["status"] != "ok":
                row["error"] = r["out"].get("error", "")
                row["first_rejected_timestep_index"] = steps_done(r["art"])
            mass_runs.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)

        year_cfg = cases["multinode_236_year"]
        base_year = runs[("multinode_236_year", "default")][1]
        year = {"S0_volume_rho0": advection_metrics(year_cfg, base_year["art"], base_year["out"], mass=False)}
        for label in ("mass_tol1e-11", "mass_rho0_tol1e-11"):
            r = runs[("multinode_236_year", label)][1]
            year[f"S2_{label}"] = advection_metrics(year_cfg, r["art"], r["out"], mass=True)
        print(json.dumps(year, ensure_ascii=False, indent=1), flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {
        "commit": commit,
        "base_solver_sha256": sha256(args.base_solver.read_bytes()),
        "solver_sha256": sha256(args.solver.read_bytes()),
        "default_identity": identity,
        "mass_runs": mass_runs,
        "multinode_236_year_advection": year,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
