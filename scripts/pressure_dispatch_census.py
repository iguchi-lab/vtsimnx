"""Diagnostic-only Ceres dispatch census on recorded test inputs and synthetic houses."""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "engine/tools"))
import compare_solvers as cs

KEYS = ("pressure_solve_calls", "pressure_ceres_calls", "pressure_ceres_refinement",
        "pressure_ceres_after_newton", "pressure_ceres_other")
ALLOWED = {key: set(cs.MODES if key == "COUPLING" else ("0", "1"))
           for key in cs.BETA_KEYS}
ALLOWED["MOIST_PT"] = {"newton_moist_repeat", "newton_moist_coupled", "0", "1"}

def record(solver, cases):
    flags = cs.recorder_flags
    cs.recorder_flags = lambda: flags() + '\ncase "$VTSIMNX_BETA_MOIST_PT" in newton_moist_repeat|newton_moist_coupled|0|1) echo MOIST_PT="$VTSIMNX_BETA_MOIST_PT" ;; esac'
    cs.record(solver, cases)

def run(exe, source, env, preserve):
    with tempfile.TemporaryDirectory(prefix="pressure-census-") as tmp:
        work = Path(tmp)
        shutil.copyfile(source, work / "input.json")
        series = source.with_name(source.stem + ".series.f64.bin")
        if series.exists():
            shutil.copyfile(series, work / "input.series.f64.bin")
        start = time.perf_counter()
        try:
            proc = subprocess.run([str(exe), "input.json", "out.json"], cwd=work, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=cs.TIMEOUT_S)
        except subprocess.TimeoutExpired:
            return {"ok": False, "error": "timeout"}
        elapsed = time.perf_counter() - start
        try:
            out = json.loads((work / "out.json").read_bytes())
        except (OSError, ValueError):
            return {"ok": False, "error": f"missing/invalid output: {proc.returncode}"}
        if out.get("status") != "ok" or proc.returncode:
            return {"ok": False, "error": str(out.get("error_code") or out.get("error") or proc.returncode)[:200]}
        m = out.get("metrics") or {}
        counts = {k: m.get(k) for k in KEYS}
        # Missing counters are not interpreted as zero; diagnosis distinguishes them.
        if all(isinstance(c, int) and c >= 0 for c in counts.values()):
            calls = counts["pressure_ceres_calls"]
            solves = sum(counts[k] for k in KEYS[2:])
            if bool(calls) != bool(solves) or solves > min(calls, counts["pressure_solve_calls"]):
                raise RuntimeError(f"Inconsistent pressure reason breakdown: {source.name}: {counts}")
        else:
            raise RuntimeError(f"Missing pressure counters on successful output: {source.name}: {counts}")
        artifact = work / out["artifact_dir"]
        files = {}
        for p in sorted(artifact.glob("*.f32.bin")):
            with p.open("rb") as f:
                files[p.name] = hashlib.file_digest(f, "sha256").hexdigest()
            shutil.copyfile(p, preserve / p.name)
        return {"ok": True, "counts": counts, "seconds": elapsed, "files": files}

def measure(a, b, pa, pb):
    """For differing output files, measure float32 values in float64 chunks."""
    measured = {}
    for name in sorted(a.keys() | b.keys()):
        if a.get(name) == b.get(name):
            continue
        x, y = pa / name, pb / name
        if not x.exists() or not y.exists() or x.stat().st_size != y.stat().st_size:
            measured[name] = {"layout_mismatch": True}
            continue
        if x.stat().st_size % 4:
            measured[name] = {"layout_mismatch": True}
            continue
        u, v = np.memmap(x, dtype="<f4", mode="r"), np.memmap(y, dtype="<f4", mode="r")
        gap, count, nonfinite = 0., 0, 0
        for i in range(0, len(u), 262144):
            m, n = np.asarray(u[i:i+262144], dtype=float), np.asarray(v[i:i+262144], dtype=float)
            finite = np.isfinite(m) & np.isfinite(n)
            nonfinite += int((~finite).sum())
            if finite.any():
                delta = np.abs(m[finite]-n[finite])
                gap = max(gap, float(delta.max()))
                count += int(np.count_nonzero(delta))
        measured[name] = {"max_abs": gap, "different_finite_values": count,
                          "nonfinite_pair_values": nonfinite}
    return measured

def replay(base, head, path):
    # Drop all solver environment overrides except the explicitly recorded flags.
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    flags = {}
    source = path
    if path.suffix == ".mode":
        for line in path.read_text().splitlines():
            k,v = line.split("=", 1)
            assert k in ALLOWED and v in ALLOWED[k], line
            flags[k] = v
            env["VTSIMNX_BETA_" + k] = v
        source = path.with_name(path.stem.split(".")[0] + ".json")
    label = path.with_suffix(".name")
    with tempfile.TemporaryDirectory(prefix="pressure-difference-") as tmp:
        pa, pb = Path(tmp) / "a", Path(tmp) / "b"
        pa.mkdir(); pb.mkdir()
        a, b = run(base, source, env, pa), run(head, source, env, pb)
        fa, fb = a.pop("files", None), b.pop("files", None)
        different = fa != fb
        differences = measure(fa, fb, pa, pb) if a["ok"] and b["ok"] and different else {}
    return {"input": source.name, "label": label.read_text().strip() if label.exists() else "",
            "flags": flags, "base": a, "head": b,
            "series_changed": different if a["ok"] and b["ok"] else None,
            "differences": differences}

def census(args):
    args.output.mkdir(parents=True, exist_ok=True)
    paths = sorted(args.cases.glob("*.json")) + sorted(args.cases.glob("*.mode"))
    if not paths:
        raise RuntimeError("No recorded inputs")
    houses = [p for p in paths if p.stem.startswith("house-")]
    # Include explicit simultaneous PTX and PT repeated modes on each synthetic
    # house, not only labels already used in tests. They do not affect defaults.
    for p in houses[:]:
        if p.suffix == ".json":
            for mode in ("newton_moist_repeat", "newton_moist_coupled"):
                v = p.with_name(p.stem + "." + mode + ".mode")
                v.write_text("MOIST_PT=" + mode + "\n")
                houses.append(v)
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        rows = list(pool.map(lambda p: replay(args.base, args.head, p),
                             (p for p in paths if p not in houses)))
    rows += [replay(args.base, args.head, p) for p in houses]
    report = {"rows": rows, "counts": {}, "binary_sha256": {}}
    for side in ("base", "head"):
        exe = getattr(args, side)
        with exe.open("rb") as f:
            report["binary_sha256"][side] = hashlib.file_digest(f, "sha256").hexdigest()
        c = Counter()
        for row in rows:
            v = row[side]
            c["ok" if v["ok"] else "error"] += 1
            if v["ok"]:
                c.update(v["counts"])
                c["cases_with_ceres"] += int(v["counts"]["pressure_ceres_calls"] > 0)
        report["counts"][side] = dict(c)
    broken = [r for r in rows if r["base"]["ok"] and not r["head"]["ok"]]
    differing_errors = [r for r in rows if not r["base"]["ok"] and not r["head"]["ok"] and r["base"]["error"] != r["head"]["error"]]
    remaining = [r for r in rows if r["head"]["ok"] and r["head"]["counts"]["pressure_ceres_calls"]]
    report["broken"] = broken
    report["differing_errors"] = differing_errors
    report["remaining"] = remaining
    report["series_changed"] = sum(r["series_changed"] is True for r in rows)
    (args.output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1, allow_nan=False))
    # Preserve input bytes and sidecars for each unresolved successful dispatch.
    repro = args.output / "remaining-inputs"
    repro.mkdir(exist_ok=True)
    for r in remaining:
        p = args.cases / r["input"]
        for source in [p, p.with_suffix(".name"), p.with_name(p.stem + ".series.f64.bin")]:
            if source.exists():
                shutil.copyfile(source, repro / source.name)
    summary = {k:v for k,v in report.items() if k not in ("rows","remaining","broken","differing_errors")}
    summary.update(total=len(rows), remaining=len(remaining), broken=len(broken), differing_errors=len(differing_errors))
    print("PRESSURE_CENSUS", json.dumps(summary, ensure_ascii=False), flush=True)
    maxima = {}
    for row in rows:
        for field, diff in row["differences"].items():
            item = maxima.setdefault(field, {"cases": 0, "max_abs": 0., "layout_mismatch": 0,
                                             "nonfinite_pair_values": 0})
            item["cases"] += 1
            item["layout_mismatch"] += int(diff.get("layout_mismatch", False))
            item["nonfinite_pair_values"] += diff.get("nonfinite_pair_values", 0)
            if diff.get("max_abs", 0.) > item["max_abs"]:
                item.update(max_abs=diff["max_abs"], input=row["input"], label=row["label"],
                            flags=row["flags"])
    print("PRESSURE_CENSUS_DIFF", json.dumps(maxima, ensure_ascii=False), flush=True)
    (args.output / "difference-maxima.json").write_text(json.dumps(maxima, ensure_ascii=False, indent=1))
    if any(m["layout_mismatch"] or m["nonfinite_pair_values"] for m in maxima.values()):
        raise RuntimeError("Unexpected output structure/nonfinite data in differing files")
    for row in remaining:
        print("PRESSURE_REMAINING", json.dumps(row, ensure_ascii=False), flush=True)
    if broken:
        raise RuntimeError(f"Regression: {len(broken)} previously successful inputs failed")
    # Remaining dispatches are observations, not a success claim.
    if remaining:
        raise RuntimeError(f"Ceres was still invoked on {len(remaining)} successful inputs")

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=("record", "restore", "houses", "census"))
    p.add_argument("--solver", type=Path)
    p.add_argument("--cases", type=Path, required=True)
    p.add_argument("--base", type=Path)
    p.add_argument("--head", type=Path)
    p.add_argument("--output", type=Path)
    p.add_argument("--jobs", type=int, default=2)
    a = p.parse_args()
    if a.command == "record":
        record(a.solver, a.cases)
    elif a.command == "restore":
        cs.restore(a.solver)
    elif a.command == "houses":
        cs.houses(a.cases)
    else:
        a.base, a.head = a.base.resolve(strict=True), a.head.resolve(strict=True)
        census(a)

if __name__ == "__main__":
    main()
