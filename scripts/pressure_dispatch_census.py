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

def run(exe, source, env):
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
        return {"ok": True, "counts": counts, "seconds": elapsed, "files": files}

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
    a, b = run(base, source, env), run(head, source, env)
    different = a.pop("files", None) != b.pop("files", None)
    return {"input": source.name, "label": label.read_text().strip() if label.exists() else "",
            "flags": flags, "base": a, "head": b,
            "series_changed": different if a["ok"] and b["ok"] else None}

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
