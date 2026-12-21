"""Issue #594 annual four-port HRV condensation verification with seasonally conditioned return air."""
import argparse, json, os, subprocess, tempfile, time
from datetime import datetime, timedelta
from itertools import product
from pathlib import Path
import numpy as np

CP,CPV,LV,RHO=1006.,1846.,2500800.,1.2
def ps(t):
    tk=np.asarray(t)+273.15
    z=373.15/tk
    water=-7.90298*(z-1)+5.02808*np.log10(z)-1.3816e-7*(10**(11.344*(1-1/z))-1)+8.1328e-3*(10**(-3.4919*(z-1))-1)+np.log10(1013.246)
    ice=-9.09718*(273.16/tk-1)-3.56654*np.log10(273.16/tk)+.876793*(1-tk/273.16)+np.log10(6.1071)
    return 100*10**np.where(np.asarray(t)>0,water,ice)

def input_model(recovery,balance,flow):
    from app.builder import build_config
    from tests_py.physics.test_hrv_mass_recovery import case
    fixed=flow=="balanced"
    raw=case(.01 if flow=="exhaust_limited" else .04,moist=True,fixed=fixed)
    n=8760
    hour=np.arange(n)
    season=np.sin(2*np.pi*(hour-2200)/n)
    to=18+13*season+1.*np.sin(2*np.pi*hour/24)
    e=.85*ps(to)
    xo=.622*e/(101325-e)
    tr=23.+2.*season
    xr=.010+.001*season
    raw["simulation"]["index"].update(length=n,timestep=3600,
        end=(datetime(2026,1,1)+timedelta(hours=n-1)).isoformat())
    raw["simulation"]["ventilation_balance"]=balance
    raw["simulation"].setdefault("log",{})["verbosity"]=0
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    # Keep one physical temperature/humidity unknown. The builder derives
    # calc_flag from nodes, so two prescribed inlets alone disable x and t.
    # A balanced conditioning loop supplies the room from a prescribed
    # seasonal reservoir without adding a net dry-air mass source.
    raw["nodes"][1].update(t=float(tr[0]),x=float(xr[0]),calc_t=True,calc_x=True)
    raw["nodes"].append(dict(key="SET",t=tr.tolist(),x=xr.tolist(),p=0.))
    raw["thermal_branches"]=[]
    raw["ventilation_branches"]=[b for b in raw["ventilation_branches"] if b["key"]!="void->R"]
    raw["ventilation_branches"] += [dict(key="SET->R",vol=.25),dict(key="R->SET",vol=.25)]
    eta_x=.1 if recovery=="total" else 0.
    raw["heat_recovery_vent"][0].update(recovery=recovery,eta_x=eta_x)
    cfg=build_config(raw,output_path=None,add_surface=False,add_capacity=False,add_moisture_capacity=False)
    assert cfg["simulation"]["calc_flag"]["t"] and cfg["simulation"]["calc_flag"]["x"]
    return cfg,eta_x

def run(exe,recovery,balance,flow):
    cfg,eta_x=input_model(recovery,balance,flow)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"input.json").write_text(json.dumps(cfg,allow_nan=False))
        env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
        start=time.monotonic()
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
        seconds=time.monotonic()-start
        if p.returncode: raise RuntimeError(p.stderr.decode(errors="replace")[-3000:])
        meta=json.loads((root/"out.json").read_bytes())
        if meta["status"]!="ok": raise RuntimeError(str(meta.get("error")))
        art=root/meta["artifact_dir"]
        schema=json.loads((art/"schema.json").read_bytes())["series"]
        def at(name,key):
            keys=schema[name]["keys"]
            a=np.fromfile(art/meta["result_files"][name],dtype="<f4").reshape(-1,len(keys))[:,keys.index(key)].astype(float)
            assert a.shape==(8760,) and np.isfinite(a).all(),(name,key,a.shape)
            return a
        to,tr=[at("thermal_temperature",k) for k in ("OA","R")]
        xo,xr=[at("humidity_x",k) for k in ("OA","R")]
        ts,te=[at("thermal_temperature",k) for k in ("H","H_exhaust")]
        xs,xe=[at("humidity_x",k) for k in ("H","H_exhaust")]
        field="vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate"
        density=1. if balance=="mass" else RHO
        ms,me,ss,ee=[density*at(field,k) for k in ("OA->H","R->H_exhaust","H->R","H_exhaust->OA")]
        assert min(ms.min(),me.min())>0.
        air=float(max(abs(ms-ss).max(),abs(me-ee).max()))
        transfer=eta_x*np.minimum(ms,me)*(xr-xo)
        ds=ms*(xo-xs)+transfer; de=me*(xr-xe)-transfer
        h=lambda t,x: CP*t+x*(LV+CPV*t)
        hl=lambda t: (CPV+2366.8)*t
        err=ms*(h(ts,xs)-h(to,xo))+me*(h(te,xe)-h(tr,xr))+ds*hl(ts)+de*hl(te)
        rhs=[(101325*x/(.622+x))/ps(t)*100 for t,x in ((ts,xs),(te,xe))]
        rh=float(max(y.max() for y in rhs))
        result=dict(recovery=recovery,balance=balance,flow=flow,seconds=seconds,
            air_kg_s=air,heat_W=float(abs(err).max()),rh=rh,
            drain_min_kg_s=float(min(ds.min(),de.min())),
            supply_wet_hours=int(np.count_nonzero(ds>1e-8)),exhaust_wet_hours=int(np.count_nonzero(de>1e-8)),
            supply_drain_kg=float(np.maximum(ds,0).sum()*3600),exhaust_drain_kg=float(np.maximum(de,0).sum()*3600))
        print("HRV_ANNUAL",json.dumps(result,allow_nan=False),flush=True)
        assert air<2e-8 and result["heat_W"]<.01 and rh<=100. and result["drain_min_kg_s"]>=-2e-9,result
        return result
def main():
    p=argparse.ArgumentParser();p.add_argument("solver",type=Path);p.add_argument("--recovery",choices=("sensible","total"),required=True)
    p.add_argument("--balance",choices=("mass","volume"),required=True);p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();rows=[];failed=False
    for flow in ("balanced","exhaust_limited","supply_limited"):
        try: rows.append(run(a.solver.resolve(strict=True),a.recovery,a.balance,flow))
        except Exception as e:
            print("HRV_FAILURE",a.recovery,a.balance,flow,str(e),flush=True)
            rows.append(dict(flow=flow,failure=str(e)));failed=True
        a.output.write_text(json.dumps(rows,indent=2,allow_nan=False))
    if failed: raise RuntimeError("HRV annual verification failed")
    assert sum(r["supply_wet_hours"]+r["exhaust_wet_hours"] for r in rows)>0
if __name__=="__main__": main()
