"""Supplemental synthetic half-year endurance, not a full-year or Tokyo-weather run."""
from copy import deepcopy
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pytest
import app.solver_runner as sr
from tests_py.physics.test_reduced_ptx_multi_duct import multi_duct_case, audit
from tests_py.physics.helpers import (assert_artifact_no_nan_inf,read_series,
    read_series_matrix,read_solver_log,run_from_raw)

p=argparse.ArgumentParser()
p.add_argument("--hours", type=int, choices=(4380,), required=True)
p.add_argument("--units",type=int,choices=(2,4),required=True)
p.add_argument("--fleet",choices=("H","C","HC"),required=True)
p.add_argument("--balance",choices=("mass","volume"),required=True)
p.add_argument("--side",choices=("base","head","compare"),required=True)
p.add_argument("--exe",type=Path)
p.add_argument("--output",type=Path,required=True)
p.add_argument("--base-data",type=Path)
p.add_argument("--head-data",type=Path)
a=p.parse_args()
n=a.hours
raw=multi_duct_case(3600,a.balance,a.fleet,a.units,n=n)
hour=np.arange(n,dtype=float)
for i,ac in enumerate(raw["aircon"]):
    outside=next(v for v in raw["nodes"] if v["key"]==f"outside{i}")
    outside["t"]=(np.asarray(outside["t"])+.45*np.sin(2*np.pi*hour/n)).tolist()
    # Different zones stop/restart independently. The other devices retain
    # their schedules. 12 nonoverlapping 2-hour OFF intervals per device.
    for j in range(360+25*i,n-2,720):
        ac["mode"][j:j+2]=["OFF","OFF"]
    assert ac["mode"].count("OFF") == 2 * len(range(360+25*i,n-2,720))

row={"case":{"units":a.units,"fleet":a.fleet,"balance":a.balance},"hours":n,
     "input_sha256":hashlib.sha256(json.dumps(raw,sort_keys=True,allow_nan=False).encode()).hexdigest(),
     "binary_sha256":{},"seconds":{},"acceptance":{},"counts":{},"max_differences":{},"period_delta_kWh":{}}
if a.side!="compare":
    data={}
    with tempfile.TemporaryDirectory() as tmp,pytest.MonkeyPatch.context() as mp:
        base=Path(tmp)
        mp.setattr(sr,"BASE_DIR",base)
        mp.delenv("VTSIMNX_BETA_COUPLING",raising=False)
        mp.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
        mp.setenv("VTSIMNX_COUPLING_PROFILE","1")
        mp.setenv("VTSIMNX_AIRCON_PROFILE","1")
        for k in (a.side,):
            mp.setattr(sr,"SOLVER_EXE",a.exe.resolve(strict=True))
            row["binary_sha256"][k]=hashlib.sha256(a.exe.read_bytes()).hexdigest()
            start=time.perf_counter()
            out,art=run_from_raw(raw_config=deepcopy(raw),run_id=k,tmp_base_dir=base,
                add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
            row["seconds"][k]=time.perf_counter()-start
            assert_artifact_no_nan_inf(art,out)
            log=read_solver_log(art,out)
            assert "Supersaturation:" not in log
            trials=[l for l in log.splitlines() if "[beta-coupling] newton_moist_coupled accepted=" in l]
            accepted=[l for l in trials if "accepted=1" in l]
            row["acceptance"][k]={"trials":len(trials),"accepted":len(accepted),"full_fleet":sum(
                f"setpoints={a.units} " in l and f"xEliminated={a.units*4} " in l for l in accepted)}
            m=out["metrics"]
            counts={f:v for f,v in m.items() if isinstance(v,int)}
            counts["inner_groups"]={name:v["calls"] for name,v in m["coupling_profile"].items() if "calls" in v}
            profile=m["aircon_profile"]
            counts["profile_omitted"]=profile["omitted"]
            counts["heat_trials"]=profile["heat_speed_trials"]
            # Compare the same complete prefix, excluding the final sampled step.
            rows=profile["rows"]
            end=min(96,rows[-1][-1]-1)
            counts["sample_hours"]=end
            exits=Counter()
            inner=Counter()
            for r in rows:
                if r[-1]>end: break
                tag=f"{r[1]}/{r[2]}"
                exits[tag]+=1
                inner[tag]+=r[3]
            counts["sample_exits"]=dict(exits)
            counts["sample_inner"]=dict(inner)
            row["counts"][k]=counts
            print("DUCT_PROFILE",json.dumps(counts),flush=True)
            fields={}
            for field in out["result_files"]:
                keys,values=read_series_matrix(art,out,field)
                if len(keys):
                    fields[field]=(keys,np.asarray(values,dtype=float))
            data[k]=fields
            def read(field,key):
                keys,values=fields[field]
                return values[:,keys.index(key)]
            audit(raw,read)
            print("MULTIDUCT_AUDIT",k,row["acceptance"][k],flush=True)
    a.output.mkdir(parents=True,exist_ok=True)
    (a.output/"metadata.json").write_text(json.dumps(row,allow_nan=False,indent=1))
    np.savez_compressed(a.output/"fields.npz",**{f:v for f,(keys,v) in data[a.side].items()})
    (a.output/"keys.json").write_text(json.dumps({f:keys for f,(keys,v) in data[a.side].items()},ensure_ascii=False))
    print("MULTIDUCT_SIDE",json.dumps(row,allow_nan=False),flush=True)
    raise SystemExit(0)
data={}
for k,path in (("base",a.base_data),("head",a.head_data)):
    meta=json.loads((path/"metadata.json").read_text())
    assert meta["input_sha256"]==row["input_sha256"] and meta["case"]==row["case"]
    for field in ("seconds","acceptance","counts","binary_sha256"):
        row[field][k]=meta[field][k]
    keys=json.loads((path/"keys.json").read_text())
    with np.load(path/"fields.npz",allow_pickle=False) as z:
        data[k]={f:(keys[f],z[f]) for f in z.files}
assert data["base"].keys()==data["head"].keys()
for field,(keys,b) in data["base"].items():
    hk,h=data["head"][field]
    assert keys==hk and b.shape==h.shape
    delta=h-b
    row["max_differences"][field]=float(np.max(abs(delta))) if delta.size else 0.
    if field in ("aircon_power","aircon_sensible_heat","aircon_latent_heat"):
        row["period_delta_kWh"][field]=dict(zip(keys,(delta.sum(axis=0)/1000).tolist()))
    if field=="thermal_temperature":
        room=[i for i,k in enumerate(keys) if k.startswith("room") and k[4:].isdigit()]
        row["room_max_T"]=float(np.max(abs(delta[:,room])))
    if field=="humidity_x":
        room=[i for i,k in enumerate(keys) if k.startswith("room") and k[4:].isdigit()]
        row["room_max_x"]=float(np.max(abs(delta[:,room])))
a.output.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,indent=1))
print("MULTIDUCT_ANNUAL",json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
assert row["acceptance"]["head"]["full_fleet"]>0
def read_side(k):
    return lambda field,key:data[k][field][1][:,data[k][field][0].index(key)]
# Reuse exactly the original short-case numerical comparisons, in
# addition to the independent annual ledgers already checked above.
audit(raw,read_side("head"),compare=read_side("base"))
