"""Independent floating and partially anchored pressure networks; gauge-invariant audit."""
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

def fan(dp, pmax, p1, qmax, q1):
    # Independent reconstruction of the smoothed pressure-flow characteristic.
    p=-dp
    w=1e-6
    a=(1.+np.tanh((p-pmax-w)/w))/2.
    b=(1.+np.tanh((p-p1-w)/w))/2.
    c=(1.+np.tanh((p-w)/w))/2.
    return ((1.-a)*b*q1*(p-pmax)/(p1-pmax)
            +c*(1.-b)*(q1+(qmax-q1)*(p-p1)/(-p1))
            +(1.-c)*qmax)

def power(dp, k, n):
    limit=1e-10
    return np.where(abs(dp)>=limit,k*np.sign(dp)*abs(dp)**(1./n),
                    k*limit**(1./n-1.)*dp)

def make_case(size, spread, seed, variant, topology):
    rng = np.random.default_rng(seed)
    use_mass=bool(seed%2)
    expected=rng.integers(-80,81,size=(HOURS//2,size))/4.
    expected=np.concatenate((expected,-expected),axis=0)
    pressure=np.column_stack((np.zeros(HOURS),expected,np.zeros((HOURS,2))))
    names=["outside"]+[f"r{i}" for i in range(size)]+["supply","exhaust"]
    t=rng.uniform(20.,33.,len(names))
    x=rng.uniform(.004,.012,len(names))
    rho=101325./(287.055*(t+273.15))
    dry=rho/(1.+x/.622) if use_mass else rho
    rho_pressure=dry*(1.+x) if use_mass else rho
    cut=size//2 if topology=="mixed" else 0
    chain={(i,i+1) for i in range(1,size) if i!=cut}
    if cut: chain.add((0,1))
    pairs=set(chain)
    for i in range(1,size+1):
        if i<=cut and rng.random()<.35: pairs.add((0,i))
        if rng.random()<.55:
            lo,hi=(1,cut+1) if i<=cut else (cut+1,size+1)
            j=int(rng.integers(lo,hi))
            if i!=j: pairs.add(tuple(sorted((i,j))))
    design=[]
    net=np.zeros_like(pressure)
    branches=[]
    for j,(u,v) in enumerate(sorted(pairs)):
        k=float(.003*10**(-spread*rng.random()))
        n=float(rng.uniform(1.,2.))
        hs,ht=rng.uniform(0.,2.,2)
        dp=(pressure[:,u]-rho_pressure[u]*9.80665*hs)-(pressure[:,v]-rho_pressure[v]*9.80665*ht)
        key=f"{names[u]}->{names[v]}"
        edge=dict(key=key,h_from=float(hs),h_to=float(ht))
        kind=j%4
        if variant=="fan" and (u,v) not in chain and kind==0:
            pmax=float(rng.uniform(15.,35.))
            p1=.4*pmax
            qmax=k*6.
            q1=.55*qmax
            edge.update(type="fan",p_max=pmax,p1=p1,q_max=qmax,q1=q1)
            q=fan(dp,pmax,p1,qmax,q1)
        elif kind in (1,2):
            # Choose area to obtain the same coefficient scale at rho0.
            alpha=.65
            loss=3.
            rk=np.where(dp>=0,rho_pressure[u],rho_pressure[v]) if use_mass else 1.2
            if kind==1:
                area=k/(alpha*np.sqrt(2./1.2))
                edge.update(type="simple_opening",alpha=alpha,area=float(area))
                q=power(dp,alpha*area*np.sqrt(2./rk),2.)
            else:
                area=k/np.sqrt(2./(1.2*loss))
                edge.update(type="pressure_loss",area=float(area),k_total=loss)
                q=power(dp,area*np.sqrt(2./(rk*loss)),2.)
        else:
            edge.update(type="gap",a=k,n=n)
            q=power(dp,k,n)
        normalized=q*np.where(q>=0,dry[u]/1.2,dry[v]/1.2) if use_mass else q
        branches.append(edge)
        design.append((u,v,key,normalized))
        net[:,u]-=normalized
        net[:,v]+=normalized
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
        ventilation_balance="mass" if use_mass else "volume",
        ventilation_density="moist" if use_mass else "dry"),
        nodes=[dict(key=key,p=float(rng.uniform(-3,3)) if 0<i<=size else 0.,
                    t=float(t[i]),x=float(x[i]),calc_p=0<i<=size,calc_t=False,
                    calc_x=False,v=40. if 0<i<=size else 0.) for i,key in enumerate(names)],
        ventilation_branches=branches,thermal_branches=[])
    if variant=="fan":
        assert any(e.get("type")=="fan" for e in branches)
    return raw,expected,design,names

def job(exe, raw, expected, design, names, d, topology):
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
        mass=raw["simulation"]["ventilation_balance"]=="mass"
        qk,qv=read_series_matrix(art,out,"vent_mass_flow_rate" if mass else "vent_flow_rate")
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
            if mass:
                actual=actual/1.2
                ulp=ulp/1.2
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
        delta=p-expected
        cut=p.shape[1]//2 if topology=="mixed" else 0
        gauge=delta[:,cut:].mean(axis=1,keepdims=True)
        delta[:,cut:]-=gauge
        return dict(ok=True,seconds=elapsed,ceres=ceres,count_consistency=count_consistency,
                    counts={k:v for k,v in m.items() if k.startswith("pressure_")},
                    max_pressure_error=float(np.max(abs(delta))),
                    max_gauge_shift=float(np.max(abs(gauge))),
                    max_flow_error=flow_error,max_artifact_balance=b,
                    balance_excess_after_f32=b_excess,audit=(b_excess<=0.))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,required=True)
    parser.add_argument("--head",type=Path,required=True)
    parser.add_argument("--size",type=int,required=True)
    parser.add_argument("--spread",type=int,required=True)
    parser.add_argument("--variant",choices=("passive","fan"),required=True)
    parser.add_argument("--topology",choices=("floating","mixed"),required=True)
    parser.add_argument("--output",type=Path,required=True)
    a=parser.parse_args()
    rows=[]
    for seed in range(4):
        raw,expected,design,names=make_case(a.size,a.spread,seed,a.variant,a.topology)
        row=dict(size=a.size,spread=a.spread,seed=seed,variant=a.variant,topology=a.topology,mode=raw["simulation"]["ventilation_balance"],
                 input_sha256=hashlib.sha256(json.dumps(raw,sort_keys=True).encode()).hexdigest())
        for k in ("base","head"):
            exe=getattr(a,k).resolve(strict=True)
            with tempfile.TemporaryDirectory() as tmp:
                row[k]=job(exe,raw,expected,design,names,Path(tmp),a.topology)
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
    # Record whether both solvers support floating networks; absence is not a successful solve.
    assert all(r[k]['ok'] and r[k]['audit'] for r in rows for k in ('base','head'))
    assert not bad and not increased and not audits and not inconsistent and not remain
if __name__=="__main__":
    main()
