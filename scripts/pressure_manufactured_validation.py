"""Manufactured nonlinear pressure networks: known root, seeded topology, independent flow balance."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pytest
from app import solver_runner as sr
from app.builder import build_config
from tests_py.physics.helpers import read_series_matrix

TOL = 1e-9
HOURS = 12

def gap(dp, a, n):
    # Manufactured pressures differ by >= .25 Pa or exactly zero.
    # The linear transition at near-zero pressure thus does not affect the root.
    return a * np.sign(dp) * abs(dp)**(1.0/n)

def make_case(size, spread, seed):
    rng = np.random.default_rng(seed)
    # The chain guarantees connectedness; half the nodes also connect to an
    # independent boundary or to a random cross edge. No gauge ambiguity.
    expected = rng.integers(-80,81,size=(HOURS//2,size)) / 4.
    expected = np.concatenate((expected, -expected), axis=0)
    pressure = np.column_stack((np.zeros(HOURS), expected, np.zeros((HOURS,2))))
    names = ["outside"] + [f"r{i}" for i in range(size)] + ["supply","exhaust"]
    pairs = {(i,i+1) for i in range(size)}
    for i in range(1,size+1):
        if rng.random() < .35:
            pairs.add((0,i))
        if rng.random() < .5:
            j=int(rng.integers(1,size+1))
            if i!=j:
                pairs.add(tuple(sorted((i,j))))
    design = []
    net = np.zeros_like(pressure)
    branches = []
    for j,(u,v) in enumerate(sorted(pairs)):
        a = float(.003 * 10**(-spread*rng.random()))
        n = float(rng.uniform(1.,2.))
        q = gap(pressure[:,u]-pressure[:,v],a,n)
        key=f"{names[u]}->{names[v]}"
        branches.append(dict(key=key,type="gap",a=a,n=n))
        design.append((u,v,key,q))
        net[:,u]-=q
        net[:,v]+=q
    # Known continuity correction: separate nonnegative inlet and outlet schedules.
    for i in range(1,size+1):
        for u,v,q in ((i,size+2,np.maximum(net[:,i],0.)),
                      (size+1,i,np.maximum(-net[:,i],0.))):
            key=f"{names[u]}->{names[v]}"
            branches.append(dict(key=key,vol=q.tolist()))
            design.append((u,v,key,q))
    start=datetime(2026,1,1)
    raw=dict(simulation=dict(index=dict(start=start.isoformat(),
        end=(start+timedelta(hours=HOURS-1)).isoformat(),timestep=3600,length=HOURS),
        tolerance=dict(ventilation=TOL),calc_flag=dict(p=True,t=False,x=False,c=False),
        ventilation_balance="volume"),
        nodes=[dict(key="outside",p=0.,t=20.,calc_p=False)] +
        [dict(key=x,p=float(rng.uniform(-3,3)),t=20.,v=40.,calc_p=True) for x in names[1:size+1]] +
        [dict(key=x,p=0.,t=20.,calc_p=False) for x in names[-2:]],
        ventilation_branches=branches,thermal_branches=[])
    return raw, expected, design, names

def job(exe, raw, expected, design, names, d):
    built=build_config(raw,output_path=None,add_surface=False,add_capacity=False,
                       add_moisture_capacity=False)
    built["simulation"].setdefault("log",{})["verbosity"]=0
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sr,"SOLVER_EXE",exe)
        mp.setattr(sr,"BASE_DIR",d)
        for var in tuple(os.environ):
            if var.startswith("VTSIMNX_"):
                mp.delenv(var)
        start=time.perf_counter()
        try:
            out=sr.run_solver(built,run_id="pressure")
        except Exception as exc:
            return {"ok":False,"error":str(exc)[:240]}
        elapsed=time.perf_counter()-start
        if out.get("status")!="ok":
            return {"ok":False,"error":str(out.get("error_code") or out.get("error"))[:240]}
        art=sr.resolve_artifact_path(out["artifact_dir"])
        pk,pv=read_series_matrix(art,out,"vent_pressure")
        qk,qv=read_series_matrix(art,out,"vent_flow_rate")
        p=np.asarray(pv,dtype=float)[:,[pk.index(x) for x in names[1:-2]]]
        q=np.asarray(qv,dtype=float)
        assert p.shape==expected.shape and len(q)==HOURS
        assert np.isfinite(p).all() and np.isfinite(q).all()
        balance=np.zeros((HOURS,len(names)))
        rounding=np.zeros_like(balance)
        flow_error=0.
        for u,v,key,target in design:
            actual=q[:,qk.index(key)]
            # Output artifacts store float32; each term contributes at most one
            # float32 ULP of representational uncertainty, independently of tolerance.
            ulp=np.abs(np.spacing(actual.astype(np.float32))).astype(float)
            balance[:,u]-=actual
            balance[:,v]+=actual
            rounding[:,u]+=ulp
            rounding[:,v]+=ulp
            flow_error=max(flow_error,float(np.max(abs(actual-target))))
        b=float(np.max(abs(balance[:,1:-2])))
        b_excess=float(np.max(abs(balance[:,1:-2])-rounding[:,1:-2]-TOL))
        m=out["metrics"]
        ceres=m["pressure_ceres_calls"]
        classified=sum(m[k] for k in ("pressure_ceres_refinement","pressure_ceres_after_newton","pressure_ceres_other"))
        # The three reasons count pressure solves, not backend dispatches.
        # One fallback solve may call Ceres several times (pipeline specification).
        count_consistency=(0 <= classified <= ceres and (classified==0)==(ceres==0))
        return dict(ok=True,seconds=elapsed,ceres=ceres,count_consistency=count_consistency,
                    counts={k:v for k,v in m.items() if k.startswith("pressure_")},
                    max_pressure_error=float(np.max(abs(p-expected))),
                    max_flow_error=flow_error,max_artifact_balance=b,
                    balance_excess_after_f32=b_excess,audit=(b_excess<=0.))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--head",type=Path,required=True)
    parser.add_argument("--size",type=int,required=True)
    parser.add_argument("--spread",type=int,required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    rows=[]
    for seed in range(4):
        raw,expected,design,names=make_case(a.size,a.spread,seed)
        row=dict(size=a.size,spread=a.spread,seed=seed,
                 input_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest())
        for k in ("base","head"):
            exe=getattr(a,k).resolve(strict=True)
            with tempfile.TemporaryDirectory() as tmp:
                row[k]=job(exe,raw,expected,design,names,Path(tmp))
        rows.append(row)
        print("MANUFACTURED_PRESSURE",json.dumps(row,allow_nan=False),flush=True)
    a.output.write_text(json.dumps(rows,indent=1,allow_nan=False))
    bad=[r for r in rows if r["base"]["ok"] and not r["head"]["ok"]]
    remain=[r for r in rows if r["head"]["ok"] and r["head"]["ceres"]]
    increased=[r for r in rows if r["base"]["ok"] and r["head"]["ok"] and r["head"]["ceres"] > r["base"]["ceres"]]
    audits=[r for r in rows if r["head"]["ok"] and not r["head"]["audit"]]
    print("MANUFACTURED_SUMMARY",json.dumps({"cases":len(rows),"broken":len(bad),
          "remaining":len(remain),"increased":len(increased),"head_audit_failures":len(audits)}),flush=True)
    inconsistent=[r for r in rows if any(r[k]["ok"] and not r[k]["count_consistency"] for k in ("base","head"))]
    assert not bad and not increased and not audits and not inconsistent and not remain
if __name__=="__main__":
    main()
