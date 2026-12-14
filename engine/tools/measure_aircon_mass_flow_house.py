#!/usr/bin/env python3
"""Aircon processed heat counted with the advected mass flow (#155, after stage 4).

Solves the stage-4 whole-house input (tutorial 18 make_house) for 8760 h with a baseline solver
(main) and the changed solver, in "volume" and "mass". Checks that "volume" artifacts are
bit-identical and compares aircon_sensible_heat with the heat given to the advected air,
ṁ c_p ΔT in the mode direction (ṁ of the suction fan branch, c_p as in the solver).

    python3 engine/tools/measure_aircon_mass_flow_house.py --solver engine/build/vtsimnx_solver \
        --baseline-solver /tmp/solver_main \
        --output docs/records/validation/aircon_mass_flow_house_2026-12-14.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from measure_vent_mass_balance_house import (  # noqa: E402
    HOUSE_SHA256, ROOT, bins, build_config, column, make_house, run, series, sha256)

RHO0, CP = 1.2, 1006.0
AC, INLET, FAN = "全館空調", "2階ホール", "2階ホール->全館空調"
BALANCES = {
    "volume": {"ventilation_balance": "volume"},
    "mass": {},
}


def metrics(r: dict, mode: np.ndarray, mass: bool) -> dict:
    q = column(r, "vent_flow_rate", FAN)
    m = column(r, "vent_mass_flow_rate", FAN) if mass else RHO0 * q
    t_ac = column(r, "thermal_temperature", AC)
    t_in = column(r, "thermal_temperature", INLET)
    sensible = column(r, "aircon_sensible_heat", AC)
    latent = column(r, "aircon_latent_heat", AC)
    power = column(r, "aircon_power", AC)
    out = {}
    for season, code in (("heating", 1), ("cooling", 2)):
        # aircon_sensible_heat counts only the mode direction (the reverse difference is 0).
        dt = np.maximum(0.0, (t_ac - t_in) if code == 1 else (t_in - t_ac))
        advected = m * CP * dt
        on = (mode == code) & (power > 0)
        hourly = on & (dt > 0.5)
        rel = np.abs(sensible[hourly] / advected[hourly] - 1.0)
        out[season] = {
            "hours": int(on.sum()),
            "aircon_sensible_heat_kwh": float(sensible[on].sum() / 1000.0),
            "advected_heat_kwh": float(advected[on].sum() / 1000.0),
            "reported_vs_advected": float(sensible[on].sum() / advected[on].sum() - 1.0),
            "hourly_max_abs_rel_diff_dt_gt_0p5k": float(rel.max()) if rel.size else None,
            "aircon_latent_heat_kwh": float(latent[on].sum() / 1000.0),
            "aircon_power_kwh": float(power[on].sum() / 1000.0),
            "airflow_mean_m3h": float(q[on].mean() * 3600.0),
            "mass_ratio_mean": float((m[on] / (RHO0 * q[on])).mean()),
            "inlet_temperature_mean_c": float(t_in[on].mean()),
        }
    out["aircon_power_kwh_year"] = float(power.sum() / 1000.0)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--baseline-solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=int, default=8760)
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    args = parser.parse_args()
    solvers = {"baseline": args.baseline_solver.resolve(), "changed": args.solver.resolve()}

    raw = make_house(args.hours, 1.0)
    mode = np.asarray(raw["aircon"][0]["mode"], dtype=int)
    cfg = build_config(raw, output_path=None)
    cfg["simulation"].setdefault("log", {})["verbosity"] = 0
    plans = []
    for solver in solvers:
        for balance, keys in BALANCES.items():
            variant = copy.deepcopy(cfg)
            variant["simulation"].update(keys)
            plans.append((solver, balance, variant))

    with tempfile.TemporaryDirectory(prefix="ac155_") as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            done = list(pool.map(lambda p: (p, run(solvers[p[0]], p[2], work, f"{p[0]}__{p[1]}")), plans))
        runs = {(p[0], p[1]): r for p, r in done}
        result = {"runs": {}}
        for (solver, balance), r in runs.items():
            row = {"status": r["out"]["status"], "seconds": r["seconds"]}
            if row["status"] == "ok":
                row.update(metrics(r, mode, mass=balance == "mass"))
            else:
                row["error"] = r["out"].get("error", "")
            result["runs"][f"{solver}_{balance}"] = row
            print(solver, balance, json.dumps(row, ensure_ascii=False), flush=True)
        a, b = runs[("baseline", "volume")], runs[("changed", "volume")]
        result["volume_bit_identical"] = bins(a) == bins(b)
        result["volume_artifact_count"] = len(bins(a))
        a, b = runs[("baseline", "mass")], runs[("changed", "mass")]
        result["mass_room_temperature_max_abs_diff_k"] = float(np.max(np.abs(
            series(a, "thermal_temperature")[1] - series(b, "thermal_temperature")[1])))

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {
        "commit": commit,
        "solver_sha256": sha256(solvers["changed"].read_bytes()),
        "baseline_solver_sha256": sha256(solvers["baseline"].read_bytes()),
        "house_input_sha256": HOUSE_SHA256,
        "house_preparation": "tutorial 18 make_house: rh95, temperature_priority, bf=0.2, Af=0.133, Ao=4.84",
        "hours": args.hours,
        "cp": CP,
        **result,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
