#!/usr/bin/env python3
"""Annual "mass" vs "volume" comparison on the saved whole-house input (#155 stage 4).

Input: tutorials/house_annual_input.json.gz (25 nodes, 384 gaps, 7 outdoor supply vents with duct
pressure loss, 2 exhaust fans, ducted central air conditioner), prepared as tutorial 18 does
(rh95, temperature priority). For each exterior-gap multiplier, `"volume"`, default mass
(opening density `"upwind"`), and mass + `"rho0"` are solved for 8760 h.

Also re-checks multinode_236_year (eps_v=1e-12) in "mass" with the operating settings that avoid
the near-zero pressure difference rejection (#155 stage 3, timestep 7394).

    python3 engine/tools/measure_vent_mass_balance_house.py --solver engine/build/vtsimnx_solver \
        --experiment-solver /tmp/solver_experiment \
        --output docs/records/validation/vent_mass_balance_house_2026-12-14.json
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
from datetime import datetime
import gzip
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ENGINE = ROOT / "engine"
sys.path.insert(0, str(ENGINE))
from app.builder import build_config  # noqa: E402

HOUSE = ROOT / "tutorials" / "house_annual_input.json.gz"
HOUSE_SHA256 = "f983ca142ad7acb1e13008ad8dd2e96be6429651250d38d03fb2598cd6a1b179"
YEAR = ENGINE / "app" / "test_json" / "multinode_236_year.json"
OUTSIDE = ("東", "西", "南", "北")
P_STD, R_DRY, RHO0, CP = 101325.0, 287.055, 1.2, 1005.0
VARIANTS = {
    "volume": {"ventilation_balance": "volume"},
    "mass": {},
    "mass_rho0": {"ventilation_opening_density": "rho0"},
}
YEAR_VARIANTS = {
    "volume": ({}, {}),
    "mass_tol1e-12": ({"ventilation_balance": "mass"}, {}),
    "mass_tol1e-11": ({"ventilation_balance": "mass"}, {"ventilation": 1e-11}),
    "mass_rtol1e-10": ({"ventilation_balance": "mass"}, {"ventilation_relative": 1e-10}),
    "mass_linear1e-8": ({"ventilation_balance": "mass"}, {"pressure_flow_linear_limit": 1e-8}),
}


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def is_exterior_gap(branch: dict) -> bool:
    ends = [s.strip() for s in branch.get("key", "").split("||", 1)[0].split("->")]
    return branch.get("type") == "gap" and len(ends) == 2 and ((ends[0] in OUTSIDE) != (ends[1] in OUTSIDE))


def make_house(hours: int, multiplier: float) -> dict:
    """Tutorial 18 make_house: same window of every series, rh95 + temperature priority."""
    payload = HOUSE.read_bytes()
    if sha256(payload) != HOUSE_SHA256:
        raise ValueError("house_annual_input.json.gz hash changed")
    config = json.loads(gzip.decompress(payload))
    index = config["simulation"]["index"]
    n = len(index)
    dates = [datetime.fromisoformat(s) for s in index]

    def window(value):
        if isinstance(value, dict):
            return {key: window(item) for key, item in value.items()}
        if isinstance(value, list):
            return value[:hours] if len(value) == n else [window(item) for item in value]
        return value

    config = window(config)
    config["simulation"]["index"] = {"start": dates[0].isoformat(), "end": dates[hours - 1].isoformat(),
                                     "length": hours, "timestep": 3600}
    branches = config["ventilation_branches"]
    config["ventilation_branches"] = [b for b in branches if multiplier or not is_exterior_gap(b)]
    for branch in config["ventilation_branches"]:
        if is_exterior_gap(branch):
            branch["a"] *= multiplier
    for ac in config["aircon"]:
        ac.pop("pre_rh", None)
        ac["control_mode"] = "temperature_priority"
        ac["ac_spec"].update(latent_method="rh95", bf=0.2, Af=0.133, Ao=4.84)
    return config


def run(solver: Path, cfg: dict, work: Path, name: str, env: dict | None = None) -> dict:
    d = work / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "in.json").write_text(json.dumps(cfg), encoding="utf-8")
    start = time.perf_counter()
    subprocess.run([str(solver), str(d / "in.json"), str(d / "out.json")], cwd=d,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, check=False,
                   env={**os.environ, **(env or {})})
    seconds = time.perf_counter() - start
    out = json.loads((d / "out.json").read_text(encoding="utf-8"))
    art = next(d.glob("artifacts*"))
    return {"out": out, "art": art, "seconds": seconds}


def series(r: dict, name: str) -> tuple[list[str], np.ndarray]:
    schema = json.loads((r["art"] / "schema.json").read_text(encoding="utf-8"))
    keys = schema["series"][name]["keys"]
    data = np.fromfile(r["art"] / r["out"]["result_files"][name], dtype="<f4").astype(float)
    return keys, data.reshape(-1, len(keys))


def column(r: dict, name: str, key: str) -> np.ndarray:
    keys, data = series(r, name)
    return data[:, keys.index(key)]


def density(t):
    return P_STD / (R_DRY * (np.asarray(t, dtype=float) + 273.15))


def house_metrics(cfg: dict, mode: np.ndarray, r: dict, mass: bool) -> dict:
    nodes = {n["key"]: n for n in cfg["nodes"]}
    rooms = [k for k, n in nodes.items() if n.get("calc_p") and n.get("v")]
    branches = {b["key"]: b for b in cfg["ventilation_branches"]}
    t_out = np.asarray(nodes["外部"]["t"], float)
    t_keys, t_all = series(r, "thermal_temperature")
    temp = {k: t_all[:, t_keys.index(k)] for k in rooms}
    q_keys, q_all = series(r, "vent_flow_rate")
    m_all = series(r, "vent_mass_flow_rate")[1] if mass else RHO0 * q_all
    length = q_all.shape[0]

    inflow = {"gap": np.zeros(length), "supply_vent": np.zeros(length)}
    inflow_mass = np.zeros(length)
    load = np.zeros(length)
    vents = {}
    for j, key in enumerate(q_keys):
        b = branches[key]
        if b["source"] not in OUTSIDE or b["target"] not in rooms:
            continue
        q, m = q_all[:, j], m_all[:, j]
        into = q > 0
        kind = "gap" if b.get("type") == "gap" else "supply_vent"
        inflow[kind] += np.where(into, q, 0.0)
        inflow_mass += np.where(into, m, 0.0)
        # Outdoor air brought to room temperature; the outflow leaves at room temperature.
        load += np.where(into, m * CP * (temp[b["target"]] - t_out), 0.0)
        if kind == "supply_vent":
            vents[key] = q
    fans = {k: q_all[:, q_keys.index(k)] for k in ("1階トイレ->北", "2階トイレ->北")}
    ac_fan = q_all[:, q_keys.index("2階ホール->全館空調")]
    # Heat the coil gives to the advected air (ṁ of the suction branch); the reported aircon
    # sensible heat counts ρ0·q instead.
    coil_dt = np.abs(t_all[:, t_keys.index("全館空調")] - t_all[:, t_keys.index("2階ホール")])
    coil_advected = m_all[:, q_keys.index("2階ホール->全館空調")] * CP * coil_dt
    sensible = column(r, "aircon_sensible_heat", "全館空調")
    latent = column(r, "aircon_latent_heat", "全館空調")
    power = column(r, "aircon_power", "全館空調")
    # aircon_sensible_heat is a magnitude; the input mode schedule tells heating (1) from cooling (2).
    heating, cooling = (mode == 1) & (power > 0), (mode == 2) & (power > 0)
    warm = temp["LD"] > t_out

    def kwh(x, mask):
        return float(x[mask].sum() / 1000.0)

    return {
        "hours": int(length),
        "heating_hours": int(heating.sum()),
        "cooling_hours": int(cooling.sum()),
        "ac_heating_sensible_kwh": kwh(sensible, heating),
        "ac_cooling_sensible_kwh": kwh(sensible, cooling),
        "ac_heating_latent_kwh": kwh(latent, heating),
        "ac_coil_advected_heating_kwh": kwh(coil_advected, heating),
        "ac_coil_advected_cooling_kwh": kwh(coil_advected, cooling),
        "ac_cooling_latent_kwh": kwh(latent, cooling),
        "ac_heating_power_kwh": kwh(power, heating),
        "ac_cooling_power_kwh": kwh(power, cooling),
        "ac_power_kwh": float(power.sum() / 1000.0),
        "outdoor_air_load_room_warmer_kwh": kwh(load, warm),
        "outdoor_air_load_room_cooler_kwh": kwh(load, ~warm),
        "outdoor_inflow_gap_m3_room_warmer": float(inflow["gap"][warm].sum() * 3600.0),
        "outdoor_inflow_vent_m3_room_warmer": float(inflow["supply_vent"][warm].sum() * 3600.0),
        "outdoor_inflow_gap_m3_room_cooler": float(inflow["gap"][~warm].sum() * 3600.0),
        "outdoor_inflow_vent_m3_room_cooler": float(inflow["supply_vent"][~warm].sum() * 3600.0),
        "outdoor_inflow_kg_room_warmer": float(inflow_mass[warm].sum() * 3600.0),
        "supply_vent_mean_m3h_room_warmer": {k: float(v[warm].mean() * 3600.0) for k, v in vents.items()},
        "exhaust_fan_mean_m3h": {k: float(v.mean() * 3600.0) for k, v in fans.items()},
        "ac_airflow_mean_m3h_heating": float(ac_fan[heating].mean() * 3600.0) if heating.any() else None,
        "ac_airflow_mean_m3h_cooling": float(ac_fan[cooling].mean() * 3600.0) if cooling.any() else None,
        "room_temperature_mean_heating_c": {k: float(v[heating].mean()) for k, v in temp.items()},
        "room_temperature_mean_cooling_c": {k: float(v[cooling].mean()) for k, v in temp.items()},
        "_temp": temp,
        "_sensible": sensible,
    }


def compare(base: dict, other: dict) -> dict:
    rel = {}
    for key, value in other.items():
        if key.startswith("_") or not isinstance(value, float) or not base.get(key):
            continue
        rel[key] = value / base[key] - 1.0
    d_temp = {k: float(np.max(np.abs(other["_temp"][k] - base["_temp"][k]))) for k in base["_temp"]}
    d_mean = {season: {k: other[f"room_temperature_mean_{season}_c"][k] - v
                       for k, v in base[f"room_temperature_mean_{season}_c"].items()}
              for season in ("heating", "cooling")}
    return {"relative_change": rel, "room_temperature_max_abs_diff_k": d_temp,
            "room_temperature_mean_diff_k": d_mean,
            "ac_sensible_max_abs_diff_w": float(np.max(np.abs(other["_sensible"] - base["_sensible"])))}


def bins(r: dict) -> dict[str, str]:
    return {p.name: sha256(p.read_bytes()) for p in sorted(r["art"].glob("*.f32.bin"))}


def final_rejection(out: dict) -> dict | None:
    events = out.get("pressure_diagnostics", {}).get("events", [])
    rejected = [e for e in events if e.get("kind") == "final_rejection"]
    return rejected[-1] if rejected else None


def near_zero_dp_experiment(solver: Path, year_cfg: dict, work: Path) -> dict:
    """Ceres stop messages at timestep 7394 and the effect of tighter stop tolerances.

    `solver` is built with docs/records/validation/vent_mass_balance_near_zero_dp_experiment.patch.
    """
    tight = {"VTSIMNX_EXP_PTOL": "1e-16", "VTSIMNX_EXP_GTOL": "1e-16"}
    result = {"solver_sha256": sha256(solver.read_bytes()), "tight_stop_tolerances": tight, "year": {}}
    runs = {}
    for balance in ("volume", "mass"):
        for label, env in (("default_stop", {}), ("tight_stop", tight)):
            cfg = copy.deepcopy(year_cfg)
            cfg["simulation"]["ventilation_balance"] = balance
            r = run(solver, cfg, work, f"exp_{balance}_{label}", env)
            runs[(balance, label)] = r
            rejection = final_rejection(r["out"])
            result["year"][f"{balance}_{label}"] = {
                "status": r["out"]["status"], "seconds": r["seconds"],
                "rejected_timestep_1based": rejection["timestep"] if rejection else None}
    a, b = runs[("volume", "default_stop")], runs[("volume", "tight_stop")]
    result["volume_bit_identical_with_tight_stop"] = bins(a) == bins(b)
    result["volume_max_abs_diff_with_tight_stop"] = {
        name: float(np.max(np.abs(series(a, name)[1] - series(b, name)[1])))
        for name in ("vent_pressure", "vent_flow_rate")}

    cfg = copy.deepcopy(year_cfg)
    offset = 7393
    for node in cfg["nodes"]:
        for key, value in node.items():
            if isinstance(value, list) and len(value) == year_cfg["simulation"]["index"]["length"]:
                node[key] = value[offset:offset + 2]
    cfg["simulation"]["index"] = {"start": "2025-11-05 02:00:00", "end": "2025-11-05 03:00:00",
                                  "length": 2, "timestep": 3600}
    cfg["simulation"]["ventilation_balance"] = "mass"
    cfg["simulation"]["log"] = {"verbosity": 3}
    r = run(solver, cfg, work, "exp_slice_messages", {"VTSIMNX_EXP_MSG": "1"})
    log = (r["art"] / "solver.log").read_text(encoding="utf-8").split("[ts=2]", 1)[1]
    lines = [line.strip() for line in log.splitlines() if "[EXP ceres]" in line or "物理収支未達" in line]
    result["timestep_7394_primary_trials"] = lines[:4]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hours", type=int, default=8760)
    parser.add_argument("--multipliers", type=float, nargs="+", default=[1.0, 0.0])
    parser.add_argument("--jobs", type=int, default=os.cpu_count() or 2)
    parser.add_argument("--experiment-solver", type=Path,
                        help="solver built with vent_mass_balance_near_zero_dp_experiment.patch (optional)")
    args = parser.parse_args()
    args.solver = args.solver.resolve()

    plans = []
    house_cfgs = {}
    modes = {}
    for mult in args.multipliers:
        raw = make_house(args.hours, mult)
        modes[mult] = np.asarray(raw["aircon"][0]["mode"], dtype=int)
        cfg = build_config(raw, output_path=None)
        cfg["simulation"].setdefault("log", {})["verbosity"] = 0
        house_cfgs[mult] = cfg
        for label, keys in VARIANTS.items():
            variant = copy.deepcopy(cfg)
            variant["simulation"].update(keys)
            plans.append((f"house_x{mult:g}", label, variant))
    year_raw = json.loads(YEAR.read_text(encoding="utf-8"))
    # 記録は同梱サンプルの ε_v=1e-12 で計測した（サンプルは #229 の追補で 1e-11 に変更）。
    year_raw["simulation"]["tolerance"]["ventilation"] = 1e-12
    year_cfg = build_config(year_raw, output_path=None)
    year_cfg["simulation"].setdefault("log", {})["verbosity"] = 0
    for label, (keys, tol) in YEAR_VARIANTS.items():
        variant = copy.deepcopy(year_cfg)
        variant["simulation"].update(keys)
        variant["simulation"]["tolerance"].update(tol)
        plans.append(("multinode_236_year", label, variant))

    with tempfile.TemporaryDirectory(prefix="vent155s4_") as tmp:
        work = Path(tmp)
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            done = list(pool.map(lambda p: (p, run(args.solver, p[2], work, f"{p[0]}__{p[1]}")), plans))
        runs = {(p[0], p[1]): r for p, r in done}

        house = {}
        for mult, cfg in house_cfgs.items():
            case = f"house_x{mult:g}"
            entry = {"exterior_gap_multiplier": mult, "variants": {}}
            metrics = {}
            for label in VARIANTS:
                r = runs[(case, label)]
                row = {"status": r["out"]["status"], "seconds": r["seconds"],
                       "pressure_event_count": r["out"].get("pressure_diagnostics", {}).get("event_count", 0)}
                if row["status"] == "ok":
                    metrics[label] = house_metrics(cfg, modes[mult], r, mass=label != "volume")
                    row.update({k: v for k, v in metrics[label].items() if not k.startswith("_")})
                else:
                    row["error"] = r["out"].get("error", "")
                entry["variants"][label] = row
                print(case, label, row["status"], f"{r['seconds']:.0f}s", flush=True)
            if "volume" in metrics:
                entry["vs_volume"] = {k: compare(metrics["volume"], metrics[k]) for k in metrics if k != "volume"}
            if "mass" in metrics and "mass_rho0" in metrics:
                entry["upwind_vs_rho0"] = compare(metrics["mass_rho0"], metrics["mass"])
            house[case] = entry
            print(json.dumps({k: v for k, v in entry.items() if k != "variants"}, ensure_ascii=False, indent=1),
                  flush=True)

        year = {}
        for label in YEAR_VARIANTS:
            r = runs[("multinode_236_year", label)]
            row = {"status": r["out"]["status"], "seconds": r["seconds"],
                   "tolerance": {**year_cfg["simulation"]["tolerance"], **YEAR_VARIANTS[label][1]}}
            if row["status"] != "ok":
                row["error"] = r["out"].get("error", "")
                row["error_code"] = r["out"].get("error_code", "")
                row["final_rejection"] = final_rejection(r["out"])
            year[label] = row
            print("multinode_236_year", label, json.dumps(row, ensure_ascii=False), flush=True)
        if YEAR_VARIANTS and all(year[k]["status"] == "ok" for k in YEAR_VARIANTS if k != "mass_tol1e-12"):
            p_keys, ref = series(runs[("multinode_236_year", "mass_tol1e-11")], "vent_pressure")
            q_keys, qref = series(runs[("multinode_236_year", "mass_tol1e-11")], "vent_flow_rate")
            for label in ("mass_rtol1e-10", "mass_linear1e-8"):
                r = runs[("multinode_236_year", label)]
                year[label]["max_abs_pressure_diff_vs_tol1e-11_pa"] = float(np.max(np.abs(
                    series(r, "vent_pressure")[1] - ref)))
                year[label]["max_abs_flow_diff_vs_tol1e-11_m3_s"] = float(np.max(np.abs(
                    series(r, "vent_flow_rate")[1] - qref)))
        experiment = None
        if args.experiment_solver:
            experiment = near_zero_dp_experiment(args.experiment_solver.resolve(), year_cfg, work)
            print(json.dumps(experiment, ensure_ascii=False, indent=1), flush=True)

    commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    result = {
        "commit": commit,
        "solver_sha256": sha256(args.solver.read_bytes()),
        "house_input_sha256": HOUSE_SHA256,
        "house_preparation": "tutorial 18 make_house: rh95, temperature_priority, bf=0.2, Af=0.133, Ao=4.84",
        "hours": args.hours,
        "house": house,
        "multinode_236_year_mass": year,
        "near_zero_dp_experiment": experiment,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
