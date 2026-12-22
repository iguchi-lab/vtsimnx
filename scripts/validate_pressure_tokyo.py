"""#416 paired PTX validation on identical annual Tokyo inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
from .paired_tokyo import verify_weather, pressure_counts
from .verify_tokyo_matrix import audit, prepare, tokyo_annual

MODE = "newton_moist_coupled"


def run(exe, root, model, mode, detailed=False):
    root.mkdir()
    # Both CLI runs use identical logging for the adoption audit.
    if detailed:
        model = json.loads(json.dumps(model))
        model["simulation"].setdefault("log", {})["verbosity"] = 1
    (root / "input.json").write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    with (root/"stderr.txt").open("w") as err:
        start=time.perf_counter()
        proc=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                            stdout=subprocess.DEVNULL,stderr=err,timeout=1800)
        elapsed=time.perf_counter()-start
    out=root/"out.json"
    if proc.returncode or not out.exists():
        raise RuntimeError(f"{mode} failed: {(root/'stderr.txt').read_text()[-3000:]}")
    meta=json.loads(out.read_bytes())
    if meta["status"]!="ok":
        for path in root.rglob("solver.log"):
            with path.open(errors="replace") as src:
                from collections import deque
                tail=deque(maxlen=100)
                for line in src:
                    if "タイムステップ終了" in line:
                        prev=line
                    if "beta-coupling" in line:
                        last=line
                    tail.append(line)
                print("ERRORLOG",mode,locals().get("prev"),locals().get("last"),"".join(tail),flush=True)
        raise RuntimeError(str(meta.get("error",meta["status"])))
    counts=Counter()
    if detailed:
        log=root/meta["artifact_dir"]/meta.get("log_file","solver.log")
        with log.open(errors="replace") as src:
            for line in src:
                if "controlOnly=1" in line: counts["control_only"]+=1
                if f"[beta-coupling] {MODE} accepted=" not in line: continue
                counts["trials"]+=1
                if "accepted=1" in line:
                    counts["accepted"]+=1
                    active=re.search(r"setpoints=(\d+)",line)
                    if active:
                        counts["accepted_active"]+=int(int(active[1])>0)
                        counts["active_coils"]+=int(active[1])
                else:
                    counts["rejected"]+=1
                    why=re.search(r"rejection=(\S+)",line)
                    if why: counts["reject_"+why[1]]+=1
    return elapsed,out,dict(counts)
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
        if key=="aircon_power":
            result["switch_diff"]=int(np.count_nonzero((a>0)!=(b>0)))
            for h,j in np.argwhere((a>0)!=(b>0))[:8]:
                print("SWITCH",h,keys[j],float(a[h,j]),float(b[h,j]),flush=True)
        if key=="thermal_temperature" and "LD" in keys:
            j=keys.index("LD")
            for h in (2335,2359,2527):
                print("LD",h,a[h-1:h+2,j].tolist(),b[h-1:h+2,j].tolist(),flush=True)
        if key=="aircon_power" and largest>1.:
            print("PEAK_W",keys[col],hour,float(a[hour,col]),float(b[hour,col]),flush=True)
        diffs[key] = result
    return diffs



def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("head",type=Path)
    p.add_argument("--method",choices=("sensible","enthalpy"),required=True)
    p.add_argument("--system",choices=("ac4","05p"),required=True)
    p.add_argument("--grade",type=int,choices=range(4,8),required=True)
    p.add_argument("--gap",type=float,choices=(0,.5,1,2,4,8),required=True)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--density",choices=("dry","moist"),required=True)
    args=p.parse_args()
    verify_weather()
    executables={k:getattr(args,k).resolve(strict=True) for k in ("base","head")}
    model=prepare(tokyo_annual.weather(),args.system,args.grade,args.gap)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=args.method=="enthalpy"
    model["simulation"].setdefault("log",{})["verbosity"]=1
    if args.density=="moist":
        model["simulation"].update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row={"density":args.density,"case":f"{args.system}-{args.grade}-{args.gap:g}","input_sha256":hashlib.sha256(data).hexdigest(),
         "method":args.method,"binary_sha256":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in executables.items()},
         "seconds":{},"audits":{},"counts":{}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        outputs={}
        # Independent directories, identical input. These parallel runs are
        # for physics verification only, not for timing comparisons.
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs={k:pool.submit(run,exe,root/k,model,k,True) for k,exe in executables.items()}
        for mode,job in reversed(jobs.items()):
            print("BEGIN",mode,row["input_sha256"],flush=True)
            seconds,out,counts=job.result()
            row.setdefault("ptx",{})[mode]=counts
            print("PTX_TRIALS",mode,json.dumps(counts),flush=True)
            assert (root/mode/"input.json").read_bytes()==data
            if args.method=="enthalpy" or args.density=="moist":
                assert counts.get("trials",0)>0, "No PTX trial"
            else:
                assert not counts.get("trials",0)
            row["seconds"][mode]=seconds
            outputs[mode]=out
            a=audit(model,out)
            row["audits"][mode]=a
            metrics=json.loads(out.read_bytes())["metrics"]
            pressure_counts(metrics)
            row["counts"][mode]={k:metrics.get(k) for k in ("coupled_iterations","pressure_solve_calls","pressure_ceres_calls","pressure_ceres_refinement","pressure_ceres_after_newton","pressure_ceres_other","aircon_recalc_total")}
        row["differences"]=compare(model,outputs["base"],outputs["head"]) if "base" in outputs else {}
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,indent=1))
    compact={"density":args.density,"base_ptx":row["ptx"]["base"],"ptx":row["ptx"]["head"],"case":row["case"],"method":row["method"],"seconds":row["seconds"],"counts":row["counts"],
             "differences":{k:v for k,v in row["differences"].items() if k.startswith(("aircon_","thermal_temperature","humidity_x"))}}
    compact["changed"]={k:v["max_abs"] for k,v in row["differences"].items() if v["max_abs"]}
    compact["checked"]=len(row["differences"])
    failed=False
    for mode,a in row["audits"].items():
        over=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling"))
        compact[mode]={k:a[k] for k in ("supersat","air_excess","balances","unmet","peak_unmet","coil_W")}
        compact[mode]["over"]=over
        failed|=bool(over or a["supersat"] or a["air_excess"])
        failed|=any(v>limit for v,limit in zip(a["balances"],(.01,1e-8,1e-6))) or a["coil_W"]>.1
    compact["base_error"]=row.get("base_error")
    print("PRESSURE_TOKYO",json.dumps(compact,ensure_ascii=False,allow_nan=False),flush=True)
    if not row["differences"] and "base_error" not in row:
        raise RuntimeError("Missing paired comparison")
    if args.method=="sensible" and row["differences"]["aircon_power"]["switch_diff"]:
        raise RuntimeError("Changed sensible equipment ON/OFF hours")
    if failed:
        raise RuntimeError("Physical audit failed")
    if row["counts"]["head"]["pressure_ceres_calls"] != 0:
        raise RuntimeError("Ceres dispatch remains; physical audit passed")

if __name__=="__main__":
    main()
