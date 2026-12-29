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
model["simulation"].setdefault("log", {})["verbosity"] = 2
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

traces={}
arrays={}
for label in ("base","head"):
    folder=Path("decision-"+label)
    folder.mkdir()
    (folder/"input.json").write_bytes(data)
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    exe=Path(f"binaries/{label}/vtsimnx_solver").resolve()
    with (folder/"console.txt").open("wb") as f:
        subprocess.run([str(exe),"input.json","out.json"],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900,check=True)
    meta=json.loads((folder/"out.json").read_text())
    assert meta["status"]=="ok",meta.get("error")
    root=folder/meta["artifact_dir"]
    traces[label]=collections.defaultdict(list)
    step=1
    with (root/meta.get("log_file","solver.log")).open(errors="replace") as f:
        for line in f:
            if "タイムステップ終了" in line:
                step+=1
            if any(k in line for k in ("airflow candidate","selected airflow ratio=","rejected speculative airflow ratio","rejected initial humidity warm start")):
                traces[label][step].append(line.strip())
    print("TRACE_STEPS",label,step-1,len(traces[label]),flush=True)
    assert step==n+1
    datafields=("aircon.power","aircon.operating_mode","aircon.room_rh","aircon.temperature_unmet","aircon.humidity_unmet","aircon.sensible_heat","aircon.latent_heat")
    arrays[label]={k:np.fromfile(root/(k+".f32.bin"),"<f4").reshape(n,-1)[:,0].astype(float) for k in datafields}
    keys=json.loads((root/"schema.json").read_text())["series"]
    temp=np.fromfile(root/"thermal.temperature.f32.bin","<f4").reshape(n,-1)
    arrays[label]["LD"]=temp[:,keys["thermal_temperature"]["keys"].index("LD")].astype(float)
a,b=arrays["base"],arrays["head"]
d=np.abs(a["aircon.power"]-b["aircon.power"])
diff=np.flatnonzero((d>1)|(np.abs(a["aircon.room_rh"]-b["aircon.room_rh"])>.01)|(a["aircon.operating_mode"]!=b["aircon.operating_mode"]))
indices=set(np.argsort(d)[-8:].tolist())
if len(diff): indices.update(range(max(0,diff[0]-2),min(n,diff[0]+3)))
indices.update(np.flatnonzero(a["aircon.operating_mode"]!=b["aircon.operating_mode"]).tolist()[:10])
for i in sorted(indices):
    out={"step":int(i+1),"values":{key:[float(a[key][i]),float(b[key][i])] for key in a},"previous":{key:[float(a[key][max(0,i-1)]),float(b[key][max(0,i-1)])] for key in ("LD","aircon.room_rh","aircon.operating_mode")},"candidates":{k:traces[k].get(i+1,[]) for k in traces}}
    print("DECISION",json.dumps(out,ensure_ascii=False),flush=True)
Path("selection-trace.json").write_text(json.dumps(traces,ensure_ascii=False))
