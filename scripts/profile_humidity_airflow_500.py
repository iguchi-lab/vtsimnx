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
trace_model = json.loads(data)
trace_model["simulation"]["log"]["verbosity"] = 2
Path("trace.json").write_text(json.dumps(trace_model, ensure_ascii=False))
exe=Path("binaries/head/vtsimnx_solver").resolve()
env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
with Path("trace.log").open("wb") as log:
    p=subprocess.run([str(exe),"trace.json","trace-out.json"],env=env,stdout=log,stderr=subprocess.STDOUT,timeout=900)
print("TRACE RETURN",p.returncode)
target = 292 if grade==4 else 265
import re
for lp in Path(".").rglob("*.log"):
    lines=lp.read_text(errors="replace").splitlines()
    if not lines: continue
    print("LOG",lp,len(lines),"SAMPLE",lines[:3])
    hits=[i for i,l in enumerate(lines) if re.search(r"\[ts="+str(target)+r"\]|ステップ\s*"+str(target)+r"\b|step[=: ]+"+str(target)+r"\b",l,re.I)]
    if not hits: continue
    start=max(0,hits[0]-5); end=min(len(lines),hits[-1]+5)
    subset=[l for l in lines[start:end] if any(k in l for k in ("humidistat:","humidity search:","airflow candidate","latent_boundary","selected airflow","能力判定","収束","逆","capacity","ステップ"))]
    print("TARGET",target,"MATCHES",len(hits),"CONTROL",len(subset))
    print("\n".join(subset[:100]+(["..."] if len(subset)>180 else [])+subset[-80:]))
