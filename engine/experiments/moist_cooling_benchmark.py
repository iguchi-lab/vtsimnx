"""#418: compare the same binary with explicit sequential and moist RAC modes.

Dry and humid running fixed-flow cooling are measured separately.
Time the solver invocation, excluding input generation, output comparison and
profiling. Repeat on the same runner with alternating execution order.
"""
import argparse
from datetime import datetime, timedelta
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np

from app.builder import build_config
from tests_py.physics.test_hvac_onoff import _raw_hvac_onoff_case
from tests_py.physics.test_multiroom_vent import _raw_two_room_opening_case

MODES = ("0", "newton_moist_rac_cool")
LIMITS = {
    "thermal.temperature.f32.bin": 5e-5,
    "humidity.x.f32.bin": 2e-8,
    "vent.flow_rate.f32.bin": 2e-6,
    "vent.pressure.f32.bin": 2e-4,
    "aircon.sensible_heat.f32.bin": .05,
    "aircon.latent_heat.f32.bin": .05,
    "aircon.power.f32.bin": .05,
}


def input_data(dt, balance, length, x, tolerance=None):
    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    sim["index"].update(timestep=dt, length=length,
                        end=(datetime(2000, 1, 1) + timedelta(seconds=dt*(length-1))).isoformat())
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled": True, "moist_enthalpy_enabled": True}
    sim["ventilation_balance"] = balance
    for index, node in enumerate(raw["nodes"]):
        room = index >= 2
        node.update(calc_x=room, x=x,
                    t=(26.01 if index == 2 else 28.) if room else [34.]*length)
        if not room:
            node["p"] = [0. if index else (20. if k % 24 < 12 else -20.) for k in range(length)]
    for branch in raw["ventilation_branches"]:
        branch["area"] *= .01
    raw["thermal_branches"].append({"key": "void->room_a", "heat_generation": 1300.})
    raw["aircon"] = _raw_hvac_onoff_case()["aircon"]
    raw["aircon"][0].update(set="room_a", outside="out_h", pre_temp=26., mode=["COOLING"]*length)
    cfg = build_config(raw, output_path=None, add_aircon=True, add_surface=False,
                       add_capacity=True, add_moisture_capacity=False)
    cfg["simulation"].setdefault("log", {})["verbosity"] = 0
    if tolerance:
        cfg["simulation"]["tolerance"].update(tolerance)
    return json.dumps(cfg, ensure_ascii=False, allow_nan=False).encode()


def run(exe, data, mode, profile):
    with tempfile.TemporaryDirectory() as temp:
        cwd = Path(temp)
        (cwd/"input.json").write_bytes(data)
        env = dict(os.environ, VTSIMNX_BETA_COUPLING=mode, VTSIMNX_NEWTON_PROFILE=str(int(profile)))
        start = time.perf_counter()
        proc = subprocess.run([str(exe), "input.json", "output.json"], cwd=cwd, env=env,
                              stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True, timeout=240)
        elapsed = time.perf_counter()-start
        if proc.returncode:
            raise RuntimeError(f"{mode}: {proc.stderr[-2000:]}")
        out = json.loads((cwd/"output.json").read_bytes())
        if out["status"] != "ok":
            raise RuntimeError(out.get("error", out["status"]))
        art = cwd/out["artifact_dir"]
        arrays = {f.name: np.fromfile(f, "<f4") for f in art.glob("*.f32.bin")}
        metrics = out["metrics"]
        return elapsed, arrays, {
            "coupled_iterations": metrics["coupled_iterations"],
            "pressure_solve_calls": metrics["pressure_solve_calls"],
            "aircon_outer_iterations": metrics.get("outer_iterations"),
            "newton_trials": proc.stderr.count("nxprof nx="),
            "newton_accepted": proc.stderr.count(" ok=1 "),
        }


def compare(exe, dt, balance, length, repeat, x):
    data = input_data(dt, balance, length, x)
    _, ref, base_counts = run(exe, data, MODES[0], True)
    _, new, candidate_counts = run(exe, data, MODES[1], True)
    assert set(ref) == set(new)
    assert all(np.isfinite(v).all() for v in (*ref.values(), *new.values()))
    differences = {k: float(np.max(np.abs(new[k]-v))) for k, v in ref.items() if v.size}
    assert all(key in differences for key in LIMITS)
    limits = dict(LIMITS)
    if balance == "mass":
        limits["vent.mass_flow_rate.f32.bin"] = 2e-6
    violations = {key: differences[key] for key, limit in limits.items() if differences[key] > limit}
    times = {mode: [] for mode in MODES}
    for i in range(repeat):
        for mode in MODES[i % 2:] + MODES[:i % 2]:
            times[mode].append(run(exe, data, mode, False)[0])
    median = {mode: statistics.median(values) for mode, values in times.items()}
    return {
        "dt": dt, "balance": balance, "steps": length, "initial_x": x,
        "counts": [base_counts, candidate_counts],
        "differences": differences, "violations": violations,
        "times_seconds": times, "median_seconds": median,
        "speed_change_percent": 100.*(median[MODES[1]]/median[MODES[0]]-1.),
    }



def diagnose(exe, dt, balance, length, x):
    """Separate finite stopping-error effects from a difference in equations.

    Only the failing fixture is recomputed, at identical stricter tolerances
    in both modes. Neither the production defaults nor screening limits change.
    """
    tight = {"coupling_humidity": 1e-10, "coupling_temperature": 1e-8,
             "coupling_pressure": 1e-8, "ventilation": 1e-9}
    default_data = input_data(dt, balance, length, x)
    tight_data = input_data(dt, balance, length, x, tight)
    result = {"dt": dt, "balance": balance, "initial_x": x,
              "tight_tolerance": tight}
    arrays = {}
    for label, data in (("default", default_data), ("tight", tight_data)):
        for mode in MODES:
            key = label + ":" + mode
            try:
                elapsed, arrays[key], counters = run(exe, data, mode, True)
                result[key] = {"seconds": elapsed, "counts": counters}
            except RuntimeError as exc:
                result[key] = {"error": str(exc)}
    limits = dict(LIMITS)
    if balance == "mass":
        limits["vent.mass_flow_rate.f32.bin"] = 2e-6
    for output in limits:
        for name, a, b in (
            ("default_difference", "default:0", "default:"+MODES[1]),
            ("tight_difference", "tight:0", "tight:"+MODES[1]),
            ("sequential_tolerance_effect", "default:0", "tight:0"),
            ("newton_tolerance_effect", "default:"+MODES[1], "tight:"+MODES[1]),
            ("newton_error_against_strict_sequential", "tight:0", "default:"+MODES[1]),
        ):
            if a not in arrays or b not in arrays:
                continue
            va, vb = arrays[a][output], arrays[b][output]
            if not va.size:
                continue
            idx = int(np.argmax(np.abs(vb-va)))
            result.setdefault(name, {})[output] = {
                "max_difference": float(abs(va[idx]-vb[idx])),
                "flat_index": idx, "reference": float(va[idx]), "comparison": float(vb[idx])}
    # An equation mismatch must also satisfy the ORIGINAL screening limits
    # under common tighter tolerances. A comparison to the default sequential
    # output alone is not a reference-accuracy check when that output itself
    # is outside the limit. Preserve and report the original violation.
    result["reference_confirmed"] = all(
        name in result and all(
            output in result[name] and result[name][output]["max_difference"] <= limit
            for output, limit in limits.items())
        for name in ("tight_difference", "newton_error_against_strict_sequential")
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver", type=Path)
    parser.add_argument("--steps", type=int, default=720)
    parser.add_argument("--repeat", type=int, default=6)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert args.steps > 0 and args.repeat >= 2
    results = []
    for dt in (60, 300, 600, 3600):
        for balance in ("volume", "mass"):
            for x in (.006, .018):
                case = compare(args.solver.resolve(), dt, balance, args.steps, args.repeat, x)
                print("MOIST_COOL_418", json.dumps(case, allow_nan=False), flush=True)
                results.append(case)
                args.output.write_text(json.dumps(results, indent=2, allow_nan=False))
    for case in results:
        if case["violations"]:
            diagnosis = diagnose(args.solver.resolve(), case["dt"], case["balance"], args.steps, case["initial_x"])
            case["diagnosis"] = diagnosis
            # Require the original sequential solution itself to violate the
            # same screening limit against its tighter reference.
            limits = dict(LIMITS, **{"vent.mass_flow_rate.f32.bin": 2e-6})
            diagnosis["reference_confirmed"] = diagnosis["reference_confirmed"] and all(
                diagnosis.get("sequential_tolerance_effect", {}).get(key, {}).get("max_difference", 0.)
                > limits[key] for key in case["violations"])
            print("MOIST_COOL_DIAG_418", json.dumps(diagnosis, allow_nan=False), flush=True)
            args.output.write_text(json.dumps(results, indent=2, allow_nan=False))
    # Do not hide the default-to-default discrepancies: list them in the
    # report even when an independently tightened sequential reference
    # establishes candidate accuracy within the original limits.
    assert all(not c["violations"] or c.get("diagnosis", {}).get("reference_confirmed")
               for c in results), "Numerical differences not resolved against strict sequential reference"
    assert all(c["counts"][1]["newton_accepted"] > 0 for c in results), "No accepted trial in a condition"


if __name__ == "__main__":
    main()
