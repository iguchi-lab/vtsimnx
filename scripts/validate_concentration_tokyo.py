"""#460: paired annual pressure refinement validation, identical Tokyo inputs."""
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
from .paired_tokyo import verify_weather
from .verify_tokyo_matrix import audit, prepare, tokyo_annual

MODE = "newton_moist_coupled"


def run(exe, root, model, mode, detailed=False):
    root.mkdir()
    # Only the untimed diagnostic run changes log verbosity.
    if detailed:
        model = json.loads(json.dumps(model))
        model["simulation"].setdefault("log", {})["verbosity"] = 1
    (root / "input.json").write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    env["VTSIMNX_BETA_MOIST_PT"] = MODE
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
        raise RuntimeError(str(meta.get("error",meta["status"])))
    counts=Counter()
    if detailed:
        log=root/meta["artifact_dir"]/meta.get("log_file","solver.log")
        with log.open(errors="replace") as src:
            for line in src:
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
                    why=re.search(r"reason=(\S+)",line)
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
        diffs[key] = result
    peak=diffs["concentration_c"]["evaluation_hour"]
    windows={}
    for key in ("concentration_c","aircon_operating_mode","aircon_power","aircon_sensible_heat","vent_mass_flow_rate","thermal_temperature"):
        keys=sa[key]["keys"]
        filename=key.replace("_",".",1)+".f32.bin" if key.startswith(("concentration_","aircon_","thermal_")) else "vent.mass_flow_rate.f32.bin"
        a=np.memmap(pa/filename,"<f4","r").reshape(-1,len(keys))[warmup:]
        b=np.memmap(pb/filename,"<f4","r").reshape(-1,len(keys))[warmup:]
        rows=[]
        for col,name in enumerate(keys):
            va=a[max(0,peak-3):peak+3,col].astype(float)
            vb=b[max(0,peak-3):peak+3,col].astype(float)
            if key!="vent_mass_flow_rate" or np.max(abs(vb-va))>1e-5:
                if key!="thermal_temperature" or name==diffs["concentration_c"]["max_key"]:
                    rows.append({"key":name,"base":va.tolist(),"head":vb.tolist()})
        windows[key]=rows
    diffs["event_window"]={"peak":peak,"start":max(0,peak-3),"series":windows}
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
    p.add_argument("--basis",choices=("per_volume","mixing_ratio"),required=True)
    p.add_argument("--diagnostics-only",action="store_true")
    args=p.parse_args()
    verify_weather()
    executables={k:getattr(args,k).resolve(strict=True) for k in ("base","head")}
    model=prepare(tokyo_annual.weather(),args.system,args.grade,args.gap)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=args.method=="enthalpy"
    model["simulation"].setdefault("log",{})["verbosity"]=0
    model["simulation"].setdefault("calc_flag",{})["c"]=True
    model["simulation"]["concentration_basis"]=args.basis
    for node in model["nodes"]:
        node["c"]=400.
        node["calc_c"]=(node.get("v",0)>0 and node.get("calc_t",False)) or node.get("type")=="aircon"
        if node["calc_c"] and node.get("v",0)>0: node["c"]=1000.
    source = next(n["key"] for n in model["nodes"] if n.get("v",0)>0 and all(n.get(k) for k in ("calc_p","calc_t","calc_x")))
    branch = next(e for e in model["ventilation_branches"] if e["target"]==source)
    branch["dust_generation"]=3.
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row={"case":f"{args.system}-{args.grade}-{args.gap:g}","input_sha256":hashlib.sha256(data).hexdigest(),
         "method":args.basis,"binary_sha256":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in executables.items()},
         "seconds":{},"audits":{},"counts":{}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        outputs={}
        order=("base","head") if (args.grade+int(args.gap*2)+(args.system=="05p"))%2==0 else ("head","base")
        for mode in order:
            seconds,out,_=run(executables[mode],root/mode,model,mode)
            row["seconds"][mode]=seconds
            outputs[mode]=out
            a=audit(model,out)
            row["audits"][mode]=a
            metrics=json.loads(out.read_bytes())["metrics"]
            row["counts"][mode]={k:metrics.get(k) for k in ("coupled_iterations","pressure_solve_calls","pressure_ceres_calls","pressure_ceres_refinement","pressure_ceres_after_newton","pressure_ceres_other","aircon_recalc_total")}
        row["differences"]=compare(model,outputs["base"],outputs["head"])
        row["concentration"]={}
        for mode,out in outputs.items():
            meta=json.loads(out.read_bytes()); path=out.parent/meta["artifact_dir"]
            schema=json.loads((path/"schema.json").read_bytes())["series"]
            entry=schema["concentration_c"]
            data=np.memmap(path/"concentration.c.f32.bin","<f4","r")
            assert data.size and np.isfinite(data).all() and data.min()>=0
            row["concentration"][mode]={"min":float(data.min()),"max":float(data.max()),"nodes":len(entry["keys"])}
        if not args.diagnostics_only:
            control=json.loads(json.dumps(model))
            control["simulation"]["calc_flag"]["c"]=False
            _,without,_=run(executables["head"],root/"without",control,"head")
            def folder(out):
                meta=json.loads(out.read_bytes())
                return out.parent/meta["artifact_dir"]
            with_c,without_c=folder(outputs["head"]),folder(without)
            files=[f for f in with_c.glob("*.f32.bin") if not f.name.startswith("concentration.")]
            for f in files:
                assert f.read_bytes()==(without_c/f.name).read_bytes(), "Passive tracer changed "+f.name
            row["passive_physical_files_equal"]=len(files)
            _,diagnostic,trials=run(executables["head"],root/"diagnostic",model,"head",detailed=True)
            assert trials.get("accepted_active",0)>0, trials
            row["trials"]=trials
            assert all(v["max_abs"]==0 for k,v in compare(model,outputs["head"],diagnostic).items() if k!="event_window")
            row["logging_equal"]=True
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,indent=1))
    compact={"case":row["case"],"method":row["method"],"seconds":row["seconds"],"counts":row["counts"],
             "differences":{k:v for k,v in row["differences"].items() if k.startswith(("aircon_","thermal_temperature","humidity_x"))}}
    failed=False
    for mode,a in row["audits"].items():
        over=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling"))
        compact[mode]={k:a[k] for k in ("supersat","air_excess","balances","unmet","peak_unmet","coil_W")}
        compact[mode]["over"]=over
        failed|=bool(over or a["supersat"] or a["air_excess"])
    print("PRESSURE_TOKYO",json.dumps(compact,ensure_ascii=False,allow_nan=False),flush=True)
    if failed:
        raise RuntimeError("Physical audit failed")

if __name__=="__main__":
    main()
