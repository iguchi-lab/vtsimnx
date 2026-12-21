"""Noncondensing HRV synthetic annual comparison for #416, not Tokyo weather."""
import argparse
from datetime import datetime, timedelta
from itertools import product
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import numpy as np

CP, CPV, LV, RHO, DT, C, W = 1006., 1846., 2500800., 1.2, 3600., 240000., 36.
MODE = "newton_moist_coupled"
N = 8760

def model(balance, recovery, qex, n):
    from app.builder import build_config
    hour = np.arange(n, dtype=float)
    annual = np.sin(2*np.pi*(hour-2400)/8760)
    daily = np.sin(2*np.pi*hour/24)
    to = 16.+5.*annual+2.*daily
    xo = .004+.0005*annual+.0002*daily
    gain = 100.-70.*annual+30.*daily
    gen = np.where(hour.astype(int)%24 < 12, 8.e-6, 3.e-6)
    def fan(q):
        return {"p_max":100.,"p1":50.,"q1":.9*q,"q_max":q}
    raw = {
        "simulation": {
            "index":{"start":"2025-01-01T00:00:00",
                     "end":(datetime(2025,1,1)+timedelta(hours=n-1)).isoformat(),
                     "timestep":int(DT),"length":n},
            "tolerance":{"ventilation":1e-9,"thermal":1e-7,"convergence":1e-7,
                         "coupling_humidity":1e-10},
            "calc_flag":{"p":True,"t":True,"x":True,"c":False},
            "coupling":{"moisture_enabled":True,"moist_enthalpy_enabled":True},
            "ventilation_balance":balance,
        },
        "nodes":[{"key":"OA","t":to.tolist(),"x":xo.tolist(),"p":0.},
                 {"key":"R","t":20.,"x":.0045,"p":0.,"v":30.,"thermal_mass":C,
                  "calc_p":True,"calc_t":True,"calc_x":True}],
        "ventilation_branches":[{"key":"R->OA","type":"gap","a":.01,"n":1.5},
                                 {"key":"void->R","vol":0.,"humidity_generation":gen.tolist(),
                                  "humidity_source_type":"vapor_injection"}],
        "thermal_branches":[{"key":"OA->R","conductance":20.},
                            {"key":"void->R","heat_generation":gain.tolist()}],
        "heat_recovery_vent":[{"key":"H","outdoor":"OA","room":"R",
                              "recovery":recovery,"eta_t":.8,"eta_x":.6,
                              "supply":fan(.02),"exhaust":fan(qex)}],
    }
    cfg = build_config(raw,output_path=None,add_aircon=False,add_surface=False,
                       add_capacity=True,add_moisture_capacity=False)
    return cfg,to,xo,gain,gen

def series(root,meta,name):
    schema = json.loads((root/"schema.json").read_bytes())
    keys = schema["series"][name]["keys"]
    data = np.fromfile(root/meta["result_files"][name],dtype="<f4").astype(float).reshape(-1,len(keys))
    assert np.isfinite(data).all(),name
    return dict(zip(keys,data.T))

def audit(root,meta,balance,recovery,prepared):
    _,to,xo,gain,gen = prepared
    t = series(root,meta,"thermal_temperature")
    x = series(root,meta,"humidity_x")
    p = series(root,meta,"vent_pressure")
    flow = series(root,meta,"vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate")
    density = 1. if balance=="mass" else RHO
    ms,me,ss,ee,gap = [density*flow[k] for k in
        ("OA->H","R->H_exhaust","H->R","H_exhaust->OA","R->OA")]
    tr,ts,te = [t[k] for k in ("R","H","H_exhaust")]
    xr,xs,xe = [x[k] for k in ("R","H","H_exhaust")]
    assert len(tr)==len(to) and np.all(np.minimum(ms,me)>0.)
    small = np.minimum(ms,me)
    h = lambda a,b: CP*a+(LV+CPV*a)*b
    eta_x = .6 if recovery=="total" else 0.
    vap = xr*(LV+CPV*tr)
    err = {
        "air":max(np.max(abs(ss-ms)),np.max(abs(ee-me)),np.max(abs(ms-me-gap))),
        "hrv_T":np.max(abs(ms*(ts-to)-.8*small*(tr-to))),
        "hrv_X":max(np.max(abs(ms*(xs-xo)-eta_x*small*(xr-xo))),
                    np.max(abs(me*(xr-xe)-ms*(xs-xo)))),
        "hrv_H":np.max(abs(ms*(h(ts,xs)-h(to,xo))-me*(h(tr,xr)-h(te,xe)))),
        "water":np.max(abs(W/DT*(xr-np.r_[.0045,xr[:-1]])+
                   me*xr+np.maximum(gap,0)*xr-ss*xs+np.minimum(gap,0)*xo-gen)),
        "heat":np.max(abs(C/DT*(tr-np.r_[20.,tr[:-1]])+
                   W/DT*(vap-np.r_[.0045*(LV+CPV*20.),vap[:-1]])+
                   20.*(tr-to)+ss*(h(tr,xr)-h(ts,xs))+
                   np.maximum(-gap,0)*(h(tr,xr)-h(to,xo))-gain-gen*(LV+CPV*tr))),
    }
    limits={"air":2e-8,"hrv_T":1e-6,"hrv_X":1e-9,"hrv_H":.003,"water":1e-8,"heat":.03}
    assert all(err[k]<limits[k] for k in err),(balance,recovery,err)
    rh = max(float(np.max(100*(101325*x[k]/(.622+x[k]))/(610.94*np.exp(17.625*t[k]/(t[k]+243.04)))))
             for k in ("R","H","H_exhaust"))
    assert rh<98.,rh
    assert not meta.get("metrics",{}).get("room_condensation")
    states={label:np.stack([field[k] for k in ("R","H","H_exhaust")])
            for label,field in (("T",t),("X",x),("P",p))}
    return {"errors":{k:float(v) for k,v in err.items()},"rh":rh,"states":states}

def run(exe,prepared,case,mode,verbose=False):
    balance,recovery,qex=case
    cfg=prepared[0]
    cfg["simulation"].setdefault("log",{})["verbosity"]=int(verbose)
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if mode!= "sequential":
        env["VTSIMNX_BETA_MOIST_PT"]=mode
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"input.json").write_text(json.dumps(cfg,allow_nan=False))
        start=time.monotonic()
        process=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                               stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=180)
        elapsed=time.monotonic()-start
        if process.returncode:
            raise RuntimeError(process.stdout.decode(errors="replace")[-4000:])
        meta=json.loads((root/"out.json").read_bytes())
        assert meta.get("status")=="ok",meta.get("error")
        art=root/meta["artifact_dir"]
        result=audit(art,meta,balance,recovery,prepared)
        result["seconds"]=elapsed
        if verbose:
            log=(art/meta.get("log_file","solver.log")).read_text(errors="replace")
            result["trials"]=log.count(f"[beta-coupling] {MODE} accepted=")
            result["accepted"]=log.count(f"[beta-coupling] {MODE} accepted=1")
            assert "Supersaturation:" not in log
        return result

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver",type=Path)
    parser.add_argument("--length",type=int,default=N)
    parser.add_argument("--output",type=Path,default=Path("hrv-ptx-annual.json"))
    args=parser.parse_args()
    modes=("sequential",MODE)
    rows=[]
    for case in product(("mass","volume"),("total","sensible"),(.01,.04)):
        prepared=model(*case,args.length)
        results={mode:[] for mode in modes}
        for order in (modes,modes[::-1]):
            for mode in order:
                results[mode].append(run(args.solver.resolve(),prepared,case,mode))
        diagnostic=run(args.solver.resolve(),prepared,case,MODE,verbose=True)
        ref=results["sequential"][0]["states"]
        row={"case":case,"modes":{},"trials":diagnostic["trials"],"accepted":diagnostic["accepted"]}
        assert row["accepted"]>0,row
        for mode,values in results.items():
            diff={k:float(np.max(abs(values[0]["states"][k]-v))) for k,v in ref.items()}
            assert diff["T"]<.001 and diff["X"]<2e-7 and diff["P"]<.001,(case,mode,diff)
            row["modes"][mode]={"seconds":statistics.median(v["seconds"] for v in values),
                "errors":{k:max(v["errors"][k] for v in values) for k in values[0]["errors"]},
                "max_rh":max(v["rh"] for v in values),"difference":diff}
        rows.append(row)
        print(json.dumps(row),flush=True)
        args.output.write_text(json.dumps(rows,indent=2)+"\n")

if __name__=="__main__":
    main()
