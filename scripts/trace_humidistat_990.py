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

folder=Path("trace-head")
folder.mkdir()
(folder/"input.json").write_bytes(data)
env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
env["VTSIMNX_COUPLING_TRACE"]="1"
exe=Path("binaries/head/vtsimnx_solver").resolve()
with (folder/"console.txt").open("wb") as f:
    p=subprocess.run([str(exe),"input.json","out.json"],cwd=folder,env=env,stdout=f,stderr=subprocess.STDOUT,timeout=900)
meta=json.loads((folder/"out.json").read_text())
print("TRACE_RESULT",p.returncode,meta.get("status"),meta.get("error"),flush=True)
patterns=("latent_boundary","humidity search:","airflow candidate","humidistat:","beta-coupling","供給湿度","境界","未収束","タイムステップ","ステップ","humidity_not_converged")
logs=collections.deque(maxlen=240)
tail=collections.deque(maxlen=50)
for lp in folder.rglob("*.log"):
    print("LOGFILE",lp,lp.stat().st_size,flush=True)
    with lp.open(errors="replace") as f:
        for line in f:
            tail.append(line)
            if any(k in line for k in patterns):
                logs.append(line)
if not logs:
    with (folder/"console.txt").open(errors="replace") as f:
        for line in f:
            tail.append(line)
            if any(k in line for k in patterns):
                logs.append(line)
out="".join(logs)+"\n--- LAST LINES ---\n"+"".join(tail)
Path("trace-summary.txt").write_text(out)
print(out[-65000:],flush=True)
