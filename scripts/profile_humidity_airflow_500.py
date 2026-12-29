"""Validation only: 500 summer hours from pinned Tokyo 2025, grade 4/6 05P."""
import collections
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scripts.paired_tokyo import verify_weather
from scripts.verify_tokyo_matrix import prepare, tokyo_annual

verify_weather()
grade = int(os.environ.get("GRADE", "6"))
model = prepare(tokyo_annual.weather(), "05p", grade, 1)
index = model["simulation"]["index"]
length = index["length"]
assert length == 9168, index
start = 408 + (datetime(2025, 7, 1)-datetime(2025, 1, 1)).days*24
n = 500
def slice_hours(v):
    if isinstance(v, dict):
        return {k:slice_hours(x) for k,x in v.items()}
    if isinstance(v, list):
        if len(v)==length and all(not isinstance(x,(dict,list)) for x in v):
            return v[start:start+n]
        return [slice_hours(x) for x in v]
    return v
model = slice_hours(model)
model["simulation"]["index"].update(start="2025-07-01T00:00:00", end=(datetime(2025,7,1)+timedelta(hours=n-1)).isoformat(), length=n)
model["simulation"].pop("warmup", None)
model["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = os.environ.get("TRANSPORT")=="enthalpy"
mode = os.environ["CONTROL"]
method = os.environ["METHOD"]
model["simulation"].setdefault("log", {})["verbosity"] = 0
units = [u for u in model["nodes"] if u.get("type")=="aircon"]
assert len(units)==1
for u in units:
    u.update(mode=[2]*n, pre_temp=[27.]*n, pre_rh=[60.]*n,
             control_mode=mode, max_overcooling=2.0)
    u["ac_spec"]["latent_method"] = method
    if method=="coil_aoaf": u["ac_spec"]["Ao"]=2.0
data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode()
raw = Path("summer-input.json")
raw.write_bytes(data)
results=[]
for label,exe in [("base",Path("binaries/base/vtsimnx_solver").resolve())]+([("head",Path("binaries/head/vtsimnx_solver").resolve())] if Path("binaries/head/vtsimnx_solver").exists() else []):
    for prof in (False,True):
        folder=Path(f"run-{label}-{int(prof)}")
        folder.mkdir()
        (folder/"input.json").write_bytes(data)
        env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
        if prof: env["VTSIMNX_AIRCON_PROFILE"]="2"
        start_time=time.monotonic()
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=folder,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        elapsed=time.monotonic()-start_time
        meta=json.loads((folder/"out.json").read_text())
        if p.returncode or meta.get("status")!="ok":
            print("FAIL",label,meta.get("error"),p.stderr[-2000:])
            # Keep running the other binary even when the baseline fails.
            diagnostic = dict(meta)
            diagnostic.pop("metrics", None)
            print("FAIL META", json.dumps(diagnostic, default=str)[:3000])
            partial = folder/meta.get("artifact_dir","missing")/"aircon.power.f32.bin"
            written = partial.stat().st_size//4 if partial.exists() else None
            print("ACCEPTED_STEPS",label,written)
            if not prof:
                trace = folder/"trace.json"
                trace_model = json.loads(data)
                trace_model["simulation"]["log"]["verbosity"] = 2
                trace.write_text(json.dumps(trace_model, ensure_ascii=False))
                with (folder/"trace.log").open("wb") as log:
                    subprocess.run([str(exe),"trace.json","trace-out.json"], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                for lp in [p for p in folder.rglob("*.log") if p.is_file()]:
                    lines=lp.read_text(errors="replace").splitlines()
                    print("TRACE",lp, "\n".join(lines[-35:])[-7000:])
                    for line in [l for l in lines if "humidistat:" in l][-12:]: print("LAST ONOFF", line)
                    for line in [l for l in lines if any(k in l for k in ("humidity search:", "airflow candidate", "latent_boundary", "時刻", "ステップ"))][-15:]: print("LAST CONTROL", line)
            results.append({"label":label,"profile":prof,"error":meta.get("error"),"seconds":elapsed,"accepted_steps":written})
            Path("summary.json").write_text(json.dumps(results,indent=2))
            break
        m=meta["metrics"]; assert m["solve_timesteps"]==n
        art=folder/meta["artifact_dir"]
        schema=json.loads((art/"schema.json").read_text())["series"]
        def read(field):
            files=field.replace("_", ".", 1)
            return np.memmap(art/(files+".f32.bin"),"<f4","r").reshape(n,-1).astype(float)
        fields={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in art.glob("*.f32.bin")}
        row={"label":label,"profile":prof,"seconds":elapsed,"input_sha256":hashlib.sha256(data).hexdigest(),"series":fields,
             "metrics":{k:v for k,v in m.items() if k in ("solve_timesteps","coupled_iterations","outer_iterations","pressure_solve_calls","aircon_recalc_total","humidity_factorizes","pressure_ms","thermal_ms","humidity_ms","aircon_ms","hvac_final")},
             "max_temperature_unmet":float(read("aircon_temperature_unmet").max()),
             "max_RH":float(read("aircon_room_rh").max()),
             "mean_RH":float(read("aircon_room_rh").mean()),
             "electricity_kWh":float(read("aircon_power").sum()/1000)}
        from scripts.audit_standard_rooms import audit
        row["room_balances"] = np.max([np.abs(b).max(axis=1) for _, b in audit(model,folder/"out.json",start=1)],axis=0).tolist()
        if prof:
            profile=m["aircon_profile"]
            assert not profile["omitted"]
            count=collections.Counter()
            cost=collections.defaultdict(float)
            step_trials=collections.Counter()
            prev={}
            for vals in profile["rows"]:
                rec=dict(zip(profile["columns"],vals))
                step=rec["step_1based"]
                why=prev.get(step,"initial")
                count[why]+=1
                cost[why]+=rec["pass_ms"]
                if rec["exit"]=="humidity_search": step_trials[step]+=1
                prev[step]=rec["exit"]
            row.update(counts=dict(count),cost_ms=dict(cost),candidate_histogram=dict(collections.Counter(step_trials.get(i,0) for i in range(1,n+1))))
        results.append(row)
        Path("summary.json").write_text(json.dumps(results,indent=2))
        print("CASE_SUMMARY",json.dumps({k:v for k,v in row.items() if k!="series"}),flush=True)

a,b=[next((r for r in results if r["label"]==k and not r["profile"]),{}) for k in ("base","head")]
if "series" in a and "series" in b:
    diffs={}
    metas=[json.loads((Path(f"run-{k}-0")/"out.json").read_text()) for k in ("base","head")]
    roots=[Path(f"run-{k}-0")/m["artifact_dir"] for k,m in zip(("base","head"),metas)]
    assert set(a["series"])==set(b["series"])
    for name in a["series"]:
        aa,bb=[np.fromfile(root/name,"<f4").astype(float) for root in roots]
        assert aa.shape==bb.shape and np.array_equal(np.isfinite(aa),np.isfinite(bb))
        finite=np.isfinite(aa)
        diffs[name]={"equal":a["series"][name]==b["series"][name],"max_abs":float(np.max(np.abs(aa[finite]-bb[finite]),initial=0))}
    def load_series(root,name):
        return np.fromfile(root/(name+".f32.bin"),"<f4").reshape(n,-1)
    pa,pb=[load_series(root,"aircon.power") for root in roots]
    indices=np.argsort(np.abs(pa[:,0]-pb[:,0]))[-10:][::-1]
    for i in indices:
        row={"step":int(i+1)}
        for name in ("aircon.power","aircon.cop","aircon.sensible_heat","aircon.latent_heat","aircon.reheat","aircon.operating_mode","aircon.room_rh","aircon.humidity_unmet","aircon.temperature_unmet"):
            row[name]=[load_series(root,name)[i].tolist() for root in roots]
        keys=json.loads((roots[0]/"schema.json").read_text())["series"]
        for name in ("thermal.temperature","humidity.x"):
            cols=keys[name.replace(".","_")]["keys"]
            wanted=[j for j,k in enumerate(cols) if k in ("LD","全館空調","AC出口","AC入口")]
            row[name]={cols[j]:[float(load_series(root,name)[i,j]) for root in roots] for j in wanted}
        print("POWER_DIFF",json.dumps(row,ensure_ascii=False))
    report={"series_count":len(diffs),"diffs":diffs,"base_seconds":a["seconds"],"head_seconds":b["seconds"]}
    print("PAIRED",json.dumps(report))
    Path("paired.json").write_text(json.dumps(report,indent=2))
