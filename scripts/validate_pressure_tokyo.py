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
from .paired_tokyo import verify_weather, pressure_counts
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
    if mode=="ref": env["VTSIMNX_BETA_MOIST_PT"]="0"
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
    d=root/meta["artifact_dir"]
    schema=json.loads((d/"schema.json").read_bytes())["series"]
    res={}
    for f in d.glob("*.f32.bin"):
        k=f.name.removesuffix(".f32.bin").replace(".","_")
        if not f.stat().st_size or not k.startswith(("thermal_temperature","humidity_x","aircon_","vent_mass_flow_rate")): continue
        keys=schema[k]["keys"]
        res[k]=(keys,np.fromfile(f,"<f4").reshape(-1,len(keys)))
    from scripts.audit_standard_rooms import audit
    # The 400 h run has no warmup. Use its first state only for the preceding storage.
    import copy
    check=copy.deepcopy(model)
    check["simulation"]["warmup"]={"steps":1}
    def get(k,v):
        keys,x=res[k]
        return x[:,keys.index(v)].astype(float)
    def h(v):
        t=get("thermal_temperature",v)
        return 1006*t+(2500800+1846*t)*get("humidity_x",v)
    unit,=[n["key"] for n in model["nodes"] if n["type"]=="aircon"]
    edge,=[e for e in res["vent_mass_flow_rate"][0] if e.endswith("->"+unit)]
    inlet=edge.split("->")[0]
    air=get("vent_mass_flow_rate",edge)*(h(inlet)-h(unit))
    q=get("aircon_sensible_heat",unit)+get("aircon_latent_heat",unit)
    err=np.max(abs(air[q>0]-q[q>0]))
    miss=abs(get("aircon_temperature_unmet",unit))
    print("COIL",mode,err,"unmet",sum(miss>.1),"max",max(miss),"kWh",sum(get("aircon_power",unit))/1000,flush=True)
    for t in (38,85,134):
        print("CHECK",mode,t,"air",air[t],"q",q[t],"x",get("humidity_x",inlet)[t],get("humidity_x",unit)[t],"LD",get("thermal_temperature","LD")[t],flush=True)
    rooms=[n["key"] for n in model["nodes"] if n.get("v",0)>0 and all(n.get(k) for k in ("calc_p","calc_t","calc_x"))]
    r=list(audit(check,out,rooms))
    maxima=np.max([abs(v).max(axis=1) for _,v in r],axis=0)
    print("BALANCE",mode,len(r),maxima,flush=True)
    assert err<=.1 and all(maxima<=[.01,1e-8,1e-6])
    return res,(d/meta.get("log_file","solver.log")).read_text().splitlines()

from engine.tools.compare_solvers import comparison_inputs
exe=Path("engine/build/vtsimnx_solver").resolve()
for name,m in comparison_inputs():
    if "湿りエンタルピー" not in name: continue
    print("CASE",name,flush=True)
    with tempfile.TemporaryDirectory() as td:
        a,al=run(exe,Path(td)/"ref",m,"ref",True)
        b,bl=run(exe,Path(td)/"new",m,"new",True)
        rooms={n["key"] for n in m["nodes"] if n.get("v",0)>0 and n.get("calc_t")}
        print("FIELDS",list(a))
        for k,(keys,x) in a.items():
            y=b[k][1]
            d=np.abs(x-y)
            t,j=np.unravel_index(d.argmax(),d.shape)
            if not d[t,j]: continue
            print("MAX",k,keys[j],t,float(x[t,j]),float(y[t,j]))
            if k=="thermal_temperature":
                cols=[i for i,key in enumerate(keys) if key in rooms]
                print("ROOM",np.max(d[:,cols]),len(cols))
                first=np.where(d.max(axis=1)>.1)[0]
                if not len(first): continue
                h=int(first[0])
                for i in sorted(set(range(max(h-2,0),h+2))|{int(t)}):
                    print("STEP",i,keys[j],x[i,j],y[i,j],d[i].max())
                    for key,(labels,v) in a.items():
                        if key.startswith("aircon_"): print("AC",key,v[i].tolist(),b[key][1][i].tolist())
                for label,log in [("ref",al),("new",bl)]:
                    step=0
                    for line in log:
                        if "[beta-coupling]" in line and step in (h,t): print("TRIAL",step,line[:240])
                        if "タイムステップ終了" in line: step+=1
                        if step in (h,t) and ("風量" in line or "空調" in line): print("CONTROL",label,step,line[:210])
