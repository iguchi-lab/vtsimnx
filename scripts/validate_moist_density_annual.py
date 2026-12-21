"""Annual passive moist-density PTX comparison; independent P/mass/energy/water audits."""
import argparse
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
import hashlib
import json
import os
import time
import tempfile

import numpy as np
import pytest
from app.builder import build_config
import app.solver_runner as sr
from tests_py.physics.test_multiroom_vent import _raw_two_room_opening_case
from tests_py.physics.helpers import read_series, read_solver_log

N = 8760
DT = 3600.
EDGES = ("out_h->room_a", "room_a->room_b", "room_b->out_l")

def make_input(buffer, generation, wind):
    raw = _raw_two_room_opening_case()
    sim = raw["simulation"]
    start = datetime(2001,1,1)
    sim["index"].update(start=start.isoformat(),end=(start+timedelta(hours=N-1)).isoformat(),length=N)
    sim["calc_flag"]["x"] = True
    sim["coupling"] = {"moisture_enabled":True,"moist_enthalpy_enabled":True}
    sim["ventilation_balance"] = "mass"
    sim["ventilation_density"] = "moist"
    sim["ventilation_opening_density"] = "upwind"
    hour = np.arange(N)
    seasonal = np.sin(2.*np.pi*(hour-24*110)/N)
    daily = np.sin(2.*np.pi*(hour-5)/24.)
    t0 = 23.+4.*seasonal+2.*daily
    t3 = 22.+3.5*seasonal-1.5*daily
    x0 = .0075+.0015*seasonal+.0005*daily
    x3 = .0065+.0012*seasonal-.0004*daily
    # Alternating non-zero pressure directions, fixed head with two amplitudes.
    p0 = wind*(1.+.25*daily)*np.where((hour//36)%2==0,1.,-1.)
    source = np.where((hour%24>=7)&(hour%24<23),2e-5,0.) if generation else np.zeros(N)
    raw["nodes"][0].update(t=t0.tolist(),x=x0.tolist(),p=p0.tolist(),calc_x=False)
    raw["nodes"][1].update(t=t3.tolist(),x=x3.tolist(),p=[0.]*N,calc_x=False)
    raw["nodes"][2].update(t=25.,x=.0065,calc_x=True)
    raw["nodes"][3].update(t=15.,x=.006,calc_x=True)
    for edge, area in zip(raw["ventilation_branches"],(.025,.04,.025)):
        edge["area"]=area
    raw["ventilation_branches"][0].update(humidity_generation=source.tolist(),humidity_source_type="vapor_injection")
    if buffer:
        raw["nodes"][2].update(moisture_capacity=18.,moisture_capacity_unit="kg/(kg/kg)")
    built=build_config(raw,output_path=None,add_aircon=False,add_surface=False,
                       add_capacity=True,add_moisture_capacity=buffer)
    material=[n for n in built["nodes"] if n.get("subtype")=="moisture"]
    if buffer:
        assert len(material)==1
        material[0]["x"]=.008
    built["simulation"].setdefault("log",{})["verbosity"]=1
    return built, (p0,t0,t3,x0,x3,source), material[0]["key"] if buffer else None

def series(art,out,name,keys):
    a=np.array([read_series(art,out,name,k) for k in keys],dtype=float).T
    assert a.shape==(N,len(keys)) and np.isfinite(a).all(),(name,a.shape)
    return a

def h(t,x):
    return 1006.*t+(2500800.+1846.*t)*x

def vap(t,x):
    return (2500800.+1846.*t)*x

def audit(a, forcing, buffer):
    p0,t0,t3,x0,x3,g=forcing
    p=np.column_stack((p0,a["p"],np.zeros(N)))
    t=np.column_stack((t0,a["t"],t3))
    x=np.column_stack((x0,a["x"],x3))
    q,m=a["q"],a["m"]
    dp=p[:,:-1]-p[:,1:]
    upstream=np.where(q>=0.,x[:,:-1],x[:,1:])
    upstreamT=np.where(q>=0.,t[:,:-1],t[:,1:])
    rhoD=101325./(287.055*(upstreamT+273.15))/(1.+upstream/.622)
    rho=rhoD*(1.+upstream)
    expected_q=.7*np.array([.025,.04,.025])*np.sign(dp)*np.sqrt(2.*abs(dp)/rho)
    mass_res=m[:,:-1]-m[:,1:]
    heat_adv=np.maximum(m[:,:-1],0.)*(h(t[:,:-2],x[:,:-2])-h(t[:,1:-1],x[:,1:-1]))
    heat_adv+=np.maximum(-m[:,1:],0.)*(h(t[:,2:],x[:,2:])-h(t[:,1:-1],x[:,1:-1]))
    heat_adv[:,0]+=10.*(t[:,2]-t[:,1])+g*(2500800.+1846.*t[:,1])
    heat_adv[:,1]+=10.*(t[:,1]-t[:,2])
    oldt=np.vstack(([25.,15.],a["t"][:-1]))
    oldx=np.vstack(([.0065,.006],a["x"][:-1]))
    heat_store=(1e6*(a["t"]-oldt)+60.*(vap(a["t"],a["x"])-vap(oldt,oldx)))/DT
    transported=m*upstream
    water_adv=transported[:,:-1]-transported[:,1:]
    water_adv[:,0]+=g
    material_res=0.
    if buffer:
        material=a["material"][:,0]
        oldmat=np.concatenate(([.008],material[:-1]))
        exchange=18./DT*(a["x"][:,0]-material)
        water_adv[:,0]-=exchange
        material_res=float(np.max(abs(18./DT*(material-oldmat)-exchange)))
    water_store=60.*(a["x"]-oldx)/DT
    # Tetens-type independent RH check well away from phase boundaries.
    saturation=610.78*np.exp(17.2694*a["t"]/(a["t"]+237.3))
    rh=101325.*a["x"]/(.622+a["x"])/saturation
    d=dict(max_mass=float(np.max(abs(mass_res))),max_heat=float(np.max(abs(heat_store-heat_adv))),
           max_water=float(np.max(abs(water_store-water_adv))),max_material=material_res,
           max_opening_flow=float(np.max(abs(q-expected_q))),
           max_density_flow=float(np.max(abs(m-q*rhoD))),max_rh=float(rh.max()),
           reversed_steps=int(np.count_nonzero(q[:,1]<0.)))
    # Existing short-term independent acceptance bounds (f32 outputs).
    assert d["max_mass"]<=2e-6 and d["max_heat"]<.1 and d["max_water"]<2e-8
    assert d["max_material"]<2e-8 and d["max_opening_flow"]<=2e-6 and d["max_density_flow"]<=2e-6
    assert 0<d["max_rh"]<1. and 0<d["reversed_steps"]<N and a["x"].min()>=0.
    return d

def solve(exe,built,forcing,material,d,enabled):
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(sr,"SOLVER_EXE",exe)
        mp.setattr(sr,"BASE_DIR",d)
        for var in tuple(os.environ):
            if var.startswith("VTSIMNX_"): mp.delenv(var)
        if enabled: mp.setenv("VTSIMNX_BETA_MOIST_PT","newton_moist_coupled")
        start=time.perf_counter()
        out=sr.run_solver(deepcopy(built),run_id="annual-density",write_manifest=False)
        sec=time.perf_counter()-start
        assert out.get("status")=="ok",out.get("error")
        art=sr.resolve_artifact_path(out["artifact_dir"])
        log=read_solver_log(art,out)
        trials=[l for l in log.splitlines() if "[beta-coupling] newton_moist_coupled " in l]
        accepted=sum("accepted=1" in l for l in trials)
        if enabled: assert accepted>0, "candidate never exercised"
        a=dict(t=series(art,out,"thermal_temperature",("room_a","room_b")),
               x=series(art,out,"humidity_x",("room_a","room_b")),
               p=series(art,out,"vent_pressure",("room_a","room_b")),
               q=series(art,out,"vent_flow_rate",EDGES),m=series(art,out,"vent_mass_flow_rate",EDGES))
        if material: a["material"]=series(art,out,"humidity_x",(material,))
        data=audit(a,forcing,bool(material))
        data.update(seconds=sec,trials=len(trials),accepted=accepted,
                    iterations=out["metrics"].get("coupled_iterations"),
                    ceres=out["metrics"].get("pressure_ceres_calls"))
        return a,data

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    for k in ("base","head","output"): parser.add_argument("--"+k,type=Path,required=True)
    parser.add_argument("--buffer",type=int,choices=(0,1),required=True)
    parser.add_argument("--generation",type=int,choices=(0,1),required=True)
    parser.add_argument("--wind",type=int,choices=(3,20),required=True)
    a=parser.parse_args()
    built,forcing,material=make_input(bool(a.buffer),bool(a.generation),a.wind)
    row=dict(buffer=a.buffer,generation=a.generation,wind=a.wind,steps=N,
             input_sha256=hashlib.sha256(json.dumps(built,sort_keys=True).encode()).hexdigest())
    results={}
    for mode in ("base","head"):
        with tempfile.TemporaryDirectory() as tmp:
            results[mode],row[mode]=solve(getattr(a,mode).resolve(strict=True),built,forcing,material,Path(tmp),mode=="head")
    row["diff"]={key:float(np.max(abs(results["head"][key]-results["base"][key]))) for key in results["head"]}
    print("DENSITY_ANNUAL",json.dumps(row,allow_nan=False),flush=True)
    a.output.write_text(json.dumps(row,allow_nan=False,indent=2))
if __name__=="__main__":
    main()
