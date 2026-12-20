"""Measure one standard-house Tokyo 2025 case for the #418 annual grid.

Use the same solver binary, actual standard controller and byte-identical input.
Keep the opt-in numerical switch separate from legacy equipment options.
"""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import tempfile
import time

import numpy as np

from .paired_tokyo import verify_weather
from .verify_tokyo_matrix import audit, prepare, tokyo_annual

MODE = {"base": None, "head": "newton_moist_auto"}


def run(exe, root, model_bytes, mode, profile=False):
    root.mkdir()
    (root / "input.json").write_bytes(model_bytes)
    env = {k: v for k, v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if MODE[mode]:
        env["VTSIMNX_BETA_MOIST_PT"] = MODE[mode]
    if mode == "head" and os.environ.get("MOIST_PT_CACHE") == "1":
        env["VTSIMNX_BETA_MOIST_ASSEMBLY_CACHE"] = "1"
    if profile:
        env["VTSIMNX_NEWTON_PROFILE"] = "1"
    with (root/"stderr.txt").open("w") as err:
        start = time.perf_counter()
        proc = subprocess.run([str(exe), "input.json", "out.json"], cwd=root, env=env,
                              stdout=subprocess.DEVNULL, stderr=err, timeout=1800)
        elapsed = time.perf_counter()-start
    out = root/"out.json"
    if proc.returncode or not out.exists():
        raise RuntimeError(f"{mode} failed: {(root/'stderr.txt').read_text()[-3000:]}")
    meta = json.loads(out.read_bytes())
    if meta["status"] != "ok":
        raise RuntimeError(str(meta.get("error", meta["status"])))
    prof = Counter()
    if profile:
        with (root/"stderr.txt").open() as src:
            for line in src:
                if not line.startswith("nxprof "):
                    continue
                m = re.search(r" ok=(\d+) .* reason=(\S+)",line)
                if m:
                    for phase in ("nx", "assemble", "schur", "iterate", "verify", "commit", "control"):
                        match = re.search(rf"\b{phase}=([0-9.]+)", line)
                        if match:
                            prof[f"ms_{phase}"] += float(match[1])
                    for key in ("evals", "reuse", "assembly_hit"):
                        match = re.search(rf"\b{key}=(\d+)", line)
                        if match:
                            prof[key] += int(match[1])
                    if int(m[1]):
                        for tag in ("active","recovery"):
                            count = re.search(rf"\b{tag}=(\d+)",line)
                            if count and int(count[1])>0:
                                prof[f"accepted_{tag}"] += 1
                    prof["trials"] += 1
                    prof["accepted" if int(m[1]) else f"reject_{m[2]}"] += 1
    return elapsed, out, dict(prof)


def compare(model, base, head):
    def artifacts(out):
        meta = json.loads(out.read_bytes())
        path = out.parent/meta["artifact_dir"]
        return path, json.loads((path/"schema.json").read_bytes())["series"]
    pa, sa = artifacts(base)
    pb, sb = artifacts(head)
    assert sa == sb, "Series schema differs"
    files = sorted(p.name for p in pa.glob("*.f32.bin"))
    assert files == sorted(p.name for p in pb.glob("*.f32.bin"))
    diffs = {}
    warmup = model["simulation"]["warmup"]["steps"]
    for name in files:
        if not (pa/name).stat().st_size:
            continue
        key = name.removesuffix(".f32.bin").replace(".", "_")
        keys = sa[key]["keys"]
        a = np.memmap(pa/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        b = np.memmap(pb/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        assert a.shape == b.shape and a.shape[0] == 8760
        largest, ss, col, hour = 0., 0., 0, 0
        for start in range(0,len(a),256):
            va, vb = a[start:start+256], b[start:start+256]
            assert np.isfinite(va).all() and np.isfinite(vb).all()
            delta = vb.astype(float)-va.astype(float)
            absd = abs(delta)
            k = np.unravel_index(absd.argmax(),absd.shape)
            if absd[k] > largest:
                largest, hour, col = float(absd[k]), start+int(k[0]), int(k[1])
            ss += float(np.square(delta).sum())
        result = {"max_abs": largest, "rmse": float(np.sqrt(ss/a.size)),
                  "max_key": keys[col], "evaluation_hour": hour}
        if key in ("thermal_temperature", "humidity_x"):
            rooms = {n["key"] for n in model["nodes"] if n.get("v",0)>0 and
                     all(n.get(k) for k in ("calc_p","calc_t","calc_x"))}
            cols = [keys.index(k) for k in sorted(rooms)]
            room_delta = b[:,cols].astype(float)-a[:,cols].astype(float)
            result["room_max_abs"] = float(abs(room_delta).max())
            result["room_rmse"] = float(np.sqrt(np.square(room_delta).mean()))
        if key in ("aircon_power","aircon_sensible_heat","aircon_latent_heat"):
            result["annual_total_base_kWh"] = float(a.sum(dtype=float)/1000)
            result["annual_total_head_kWh"] = float(b.sum(dtype=float)/1000)
        diffs[key] = result
    return diffs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("solver",type=Path)
    p.add_argument("--system", choices=("ac4","05p"), required=True)
    p.add_argument("--grade",type=int,choices=range(4,8),default=4)
    p.add_argument("--gap",type=float,choices=(0,.5,1,2,4,8),default=8)
    p.add_argument("--repeat",type=int,default=2)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--profile-only", action="store_true")
    args = p.parse_args()
    assert args.repeat >= 2
    verify_weather()
    exe = args.solver.resolve(strict=True)
    model = prepare(tokyo_annual.weather(),args.system,args.grade,args.gap)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"] = True
    model["simulation"].setdefault("log",{})["verbosity"] = 0
    data = json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    ns = model["nodes"]
    shape = {"nodes": len(ns), "node_types": dict(Counter(n.get("type","normal") for n in ns)),
             "pressure_unknowns": sum(bool(n.get("calc_p")) for n in ns),
             "nonlayer_temperature_unknowns": sum(bool(n.get("calc_t")) and n.get("type")!="layer" for n in ns),
             "layer_temperature_unknowns": sum(bool(n.get("calc_t")) and n.get("type")=="layer" for n in ns),
             "layer_moisture_unknowns": sum(bool(n.get("calc_x")) and n.get("type")=="layer" for n in ns)}
    summary = {"case": f"{args.system}-{args.grade}-{args.gap:g}", "input_sha256": hashlib.sha256(data).hexdigest(),
               "shape":shape, "assembly_cache":os.environ.get("MOIST_PT_CACHE") == "1", "steady_timing": {"base":[],"head":[]}, "audits":{}, "counts":{}}
    print("MOIST_PILOT_INPUT",json.dumps(shape),flush=True)
    if args.profile_only:
        with tempfile.TemporaryDirectory() as temp:
            _, _, profile = run(exe,Path(temp)/"profile-head",data,"head",True)
        assert profile.get("accepted",0)>0
        summary["trial_profile"] = profile
        args.output.write_text(json.dumps(summary,ensure_ascii=False,indent=1))
        print("MOIST_PILOT_PHASES",json.dumps(profile),flush=True)
        return
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        for n in range(args.repeat):
            pair = {}
            for mode in (("base","head") if n%2==0 else ("head","base")):
                sec,out,_ = run(exe,root/f"{n}-{mode}",data,mode)
                summary["steady_timing"][mode].append(sec)
                pair[mode] = out
                meta = json.loads(out.read_bytes())
                summary["counts"][mode] = {k:meta["metrics"].get(k) for k in
                                          ("coupled_iterations","pressure_solve_calls","aircon_recalc_total","outer_iterations")}
            if n == 0:
                for mode in MODE:
                    summary["audits"][mode] = audit(model,pair[mode])
                summary["differences"] = compare(model,pair["base"],pair["head"])
                first_head = pair["head"]
            else:
                assert all(v["max_abs"]==0 for v in compare(model,first_head,pair["head"]).values())
        _, profile_out, profile = run(exe,root/"profile-head",data,"head",True)
        assert all(v["max_abs"]==0 for v in compare(model,first_head,profile_out).values())
        summary["trial_profile"] = profile
    summary["median_seconds"] = {k:statistics.median(v) for k,v in summary["steady_timing"].items()}
    args.output.write_text(json.dumps(summary,ensure_ascii=False,allow_nan=False,indent=1))
    print("MOIST_ANNUAL",json.dumps({k:summary[k] for k in
        ("case","shape","assembly_cache","median_seconds","counts","trial_profile","differences")},ensure_ascii=False),flush=True)
    for mode,a in summary["audits"].items():
        over=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values()
                 for m in ("heating","cooling"))
        print("MOIST_ANNUAL_AUDIT",json.dumps({"case":summary["case"],"mode":mode,"over":over,"supersat":a["supersat"],
              "air_excess":a["air_excess"],"balances":a["balances"],"unmet":a["unmet"],
              "peak_unmet":a["peak_unmet"],"coil_W":a["coil_W"]}),flush=True)
        assert not (over or a["supersat"] or a["air_excess"]), f"{mode}: physical check failed"
    # Zero adoption is a meaningful negative result, not a failed solver.
    # Keep it visible and decide the eligible adoption scope after the grid.
    if not summary["trial_profile"].get("accepted",0):
        print("MOIST_ANNUAL_NO_ADOPTION",summary["case"],flush=True)


if __name__ == "__main__":
    main()
