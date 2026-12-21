"""Controlled 8760-hour mixed heating/cooling endurance check; not Tokyo weather."""
import argparse, hashlib, inspect, json, tempfile, time
from pathlib import Path
import numpy as np
import pytest
import app.solver_runner as sr
from engine.tests_py.physics import test_dry_coupling_default as mod
from engine.tests_py.physics.helpers import read_series_matrix, read_solver_log

p=argparse.ArgumentParser()
p.add_argument("--balance",required=True)
p.add_argument("--units",type=int,required=True)
p.add_argument("--hrv",type=int,required=True)
a=p.parse_args()
fn=mod.test_reduced_ptx_direct_cooling_fleet
src=inspect.getsource(fn)
src=src[src.index("def test_reduced"):]
assert src.count("n=8")==1 and src.count('[last_mode]*3+["OFF"]*2+[last_mode]*3')==1
src=src.replace("n=8","n=8760").replace('[last_mode]*3+["OFF"]*2+[last_mode]*3','[last_mode]*3+["OFF"]*2+[last_mode]*(n-5)')
ns=dict(mod.__dict__)
runs=[]
original=mod.run_from_raw
def capture(**kw):
    digest=hashlib.sha256(json.dumps(kw["raw_config"],sort_keys=True).encode()).hexdigest()
    start=time.perf_counter()
    out,art=original(**kw)
    log=read_solver_log(art,out)
    data={}
    for field in out["result_files"]:
        keys,values=read_series_matrix(art,out,field)
        data[field]=(keys,np.asarray(values))
    runs.append(dict(seconds=time.perf_counter()-start,input_sha256=digest,data=data,
        accepted=log.count("[beta-coupling] newton_moist_coupled accepted=1")))
    return out,art
ns["run_from_raw"]=capture
exec(compile(src,"extended_mixed_fleet","exec"),ns)
with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
    mp.setattr(sr,"BASE_DIR",Path(tmp))
    ns[fn.__name__](Path(tmp),mp,3600,a.balance,a.units,bool(a.hrv),mixed=True)
assert len(runs)==2 and runs[0]["input_sha256"]==runs[1]["input_sha256"]
diff={}
for field,(keys,base) in runs[0]["data"].items():
    hk,head=runs[1]["data"][field]
    assert keys==hk and base.shape==head.shape
    if base.size:
        diff[field]=float(np.max(np.abs(head-base)))
energy={}
for field in ("aircon_power","aircon_sensible_heat","aircon_latent_heat"):
    if field in runs[0]["data"]:
        delta=(runs[1]["data"][field][1]-runs[0]["data"][field][1]).sum(axis=0)/1000.
        energy[field]=dict(zip(runs[0]["data"][field][0],delta.tolist()))
result=dict(binary_sha256=hashlib.sha256(Path(sr.SOLVER_EXE).read_bytes()).hexdigest(),annual_delta_kWh=energy,case=vars(a),hours=8760,input_sha256=runs[0]["input_sha256"],
    seconds=[r["seconds"] for r in runs],accepted=runs[1]["accepted"],max_differences=diff,
    checks="All original room/coil/HRV heat, water, dry-air, capacity, supersaturation, finite-value and sequential comparisons passed")
Path("mixed-annual.json").write_text(json.dumps(result,indent=2))
print(json.dumps(result,indent=2))
