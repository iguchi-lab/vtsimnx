"""Synthetic annual wet cooling duct validation, including seasonal shutdown. Not Tokyo weather."""
import argparse
from datetime import datetime, timedelta
from itertools import product
import json, os, subprocess, tempfile, time, re
from pathlib import Path
import numpy as np

CP, CPV, LV, RHO, DT=1006.,1846.,2500800.,1.2,3600.
T0,X0=27.,.012
MODE="newton_moist_coupled"

def prepare(n,balance,rooms,method):
    from app.builder import build_config
    from tests_py.test_humidistat_fan_network import fan_case
    raw=fan_case(method,control="temperature_priority")
    hour=np.arange(n)
    cycle=np.sin(2*np.pi*(hour-2200)/8760)
    to=28.+5.*cycle+1.5*np.sin(2*np.pi*hour/24)
    xo=.0125+.003*cycle
    raw["simulation"]["index"].update(length=n,timestep=3600,end=(datetime(2000,1,1)+timedelta(hours=n-1)).isoformat())
    raw["simulation"]["coupling"]={"moisture_enabled":True,"moist_enthalpy_enabled":True}
    raw["simulation"]["ventilation_balance"]=balance
    raw["simulation"]["tolerance"]={"ventilation":1e-6,"thermal":1e-6,"convergence":1e-6,"coupling_humidity":1e-8}
    raw["nodes"][0].update(t=to.tolist(),x=xo.tolist())
    for node in raw["nodes"][1:]:
        node.update(t=T0,x=X0)
    raw["nodes"][1].update(calc_p=False,thermal_mass=240000.)
    raw["nodes"][2]["v"]=0.
    raw["thermal_branches"][0]["conductance"]=250.
    for branch in raw["ventilation_branches"][-2:]:
        branch["area"]=.09
    raw["aircon"][0].update(pre_temp=T0,mode=["COOLING" if t>28.5 else "OFF" for t in to])
    ledger={"room":(48.,240000.,250.)}
    if rooms==2:
        raw["nodes"].append(dict(key="R2",t=T0,x=X0,v=30.,thermal_mass=180000.,
                                 calc_t=True,calc_x=True,calc_p=True,p=0.))
        raw["thermal_branches"].append(dict(key="outside->R2",conductance=80.))
        raw["ventilation_branches"].extend([dict(key="supply->R2",alpha=.65,area=.05),
                                             dict(key="R2->return",alpha=.65,area=.05)])
        ledger["R2"]=(36.,180000.,80.)
    cfg=build_config(raw,output_path=None,add_aircon=True,add_surface=False,add_capacity=True,add_moisture_capacity=False)
    return cfg,to,xo,ledger

def read(root,meta,name):
    keys=json.loads((root/"schema.json").read_bytes())["series"][name]["keys"]
    a=np.fromfile(root/meta["result_files"][name],dtype="<f4").reshape(-1,len(keys)).astype(float)
    assert np.isfinite(a).all(),name
    return dict(zip(keys,a.T))

def audit(root,meta,case,prepared):
    balance,rooms,method=case
    _,to,xo,ledger=prepared
    t=read(root,meta,"thermal_temperature"); x=read(root,meta,"humidity_x")
    f=read(root,meta,"vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate")
    rho=1. if balance=="mass" else RHO
    f={k:rho*v for k,v in f.items()}
    t["outside"]=to; x["outside"]=xo
    q=read(root,meta,"aircon_sensible_heat")["AC"]
    latent=read(root,meta,"aircon_latent_heat")["AC"]
    power=read(root,meta,"aircon_power")["AC"]
    total=q+latent
    h=lambda a,b: CP*a+(LV+CPV*a)*b
    errs=dict(air=0.,water=0.,heat=0.,coil=0.)
    for k,(waterCap,heatCap,ua) in ledger.items():
        tr,xr=t[k],x[k]
        adv=np.zeros_like(tr); mass=np.zeros_like(tr); water=np.zeros_like(tr)
        for edge,m in f.items():
            a,b=edge.split("->")
            if b==k:
                adv+=np.maximum(m,0)*(h(t[a],x[a])-h(tr,xr))
                water+=np.maximum(m,0)*x[a]+np.minimum(m,0)*xr
                mass+=m
            elif a==k:
                adv+=np.maximum(-m,0)*(h(t[b],x[b])-h(tr,xr))
                water+=np.maximum(-m,0)*x[b]-np.maximum(m,0)*xr
                mass-=m
        vap=xr*(LV+CPV*tr)
        errs["air"]=max(errs["air"],float(abs(mass).max()))
        errs["water"]=max(errs["water"],float(abs(waterCap/DT*(xr-np.r_[X0,xr[:-1]])-water).max()))
        errs["heat"]=max(errs["heat"],float(abs(heatCap/DT*(tr-np.r_[T0,tr[:-1]])+
            waterCap/DT*(vap-np.r_[X0*(LV+CPV*T0),vap[:-1]])+ua*(tr-to)-adv).max()))
    mi=f["return->AC"]
    errs["coil"]=float(abs(total-mi*(h(t["return"],x["return"])-h(t["AC"],x["AC"]))).max())
    limits={"air":4e-7,"water":5e-8,"heat":.12,"coil":.08}
    assert all(errs[k]<limits[k] for k in errs),(case,errs)
    assert float(total.max())<=7664.646+.03 and min(q)>=-.02 and min(latent)>=-.02
    assert max(latent)>1.,(case,'no wet coil')
    assert not meta["metrics"].get("room_condensation")
    # Use the same Goff-Gratch saturation convention as the engine (but
    # independently evaluate from the saved f32 temperatures and humidities).
    # The earlier Magnus approximation shifted the saturation boundary by
    # 0.15 percentage points at these coil temperatures.
    def rh_series(t, x):
        tk=t+273.15
        ratio=373.15/tk
        water=-7.90298*(ratio-1)+5.02808*np.log10(ratio)-1.3816e-7*(10**(11.344*(1-1/ratio))-1)+8.1328e-3*(10**(-3.4919*(ratio-1))-1)+np.log10(1013.246)
        ice=-9.09718*(273.16/tk-1)-3.56654*np.log10(273.16/tk)+.876793*(1-tk/273.16)+np.log10(6.1071)
        ps=100*10**np.where(t>0,water,ice)
        return (101325*x/(.622+x))/ps*100
    rhs={k:rh_series(t[k],x[k]) for k in (*ledger,"AC","return","supply")}
    kmax=max(rhs,key=lambda k:float(rhs[k].max()))
    imax=int(np.argmax(rhs[kmax])); rh=float(rhs[kmax][imax])
    assert rh<=100.,(kmax,imax,rh,float(t[kmax][imax]),float(x[kmax][imax]))
    states={k:np.stack([field[r] for r in ledger]) for k,field in (("T",t),("X",x))}
    return {"errors":errs,"rh":rh,"states":states,"q_kWh":float(total.sum()/1000),"latent_kWh":float(latent.sum()/1000),
            "power_kWh":float(power.sum()/1000),"q_max":float(total.max())}

def run(exe,case,prepared,mode,profile=False):
    cfg=prepared[0]
    cfg["simulation"].setdefault("log",{})["verbosity"]=0
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if mode!="base": env["VTSIMNX_BETA_MOIST_PT"]=MODE
    if profile: env["VTSIMNX_NEWTON_PROFILE"]="1"
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"input.json").write_text(json.dumps(cfg,allow_nan=False))
        start=time.monotonic()
        process=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
            stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
        elapsed=time.monotonic()-start
        if process.returncode: raise RuntimeError(process.stderr.decode(errors="replace")[-3000:])
        meta=json.loads((root/"out.json").read_bytes())
        if meta["status"]!="ok":
            # Preserve the distinction between a new failure and a pre-existing
            # sequential failure. Continue with the other mode/cases.
            tail=""
            art=root/meta.get("artifact_dir","")
            log=art/meta.get("log_file","solver.log")
            if log.exists(): tail=log.read_text(errors="replace")[-5000:]
            raise RuntimeError(f"{case} {mode}: {meta.get('error')}; log={tail}")
        row=audit(root/meta["artifact_dir"],meta,case,prepared)
        row["seconds"]=elapsed
        # The CLI counters are independent of the Newton profile, which
        # covers only the coupled trial (and is reported in milliseconds).
        row["solver_metrics"]={k:v for k,v in meta["metrics"].items()
                               if isinstance(v,(int,float)) and np.isfinite(v)}
        row["timing_ms"]={t["name"]:t["duration_ms"] for t in meta["timings"]
                          if not t.get("meta")}
        if profile:
            log=process.stderr.decode(errors="replace")
            accepted=re.findall(r"^nxprof .*\bok=1 .*\bactive=([0-9]+)",log,re.M)
            row["accepted"]=len(accepted);row["active"]=sum(int(a)>0 for a in accepted)
            row["trials"]=log.count("nxprof ")
            phases=("nx","assemble","schur","iterate","verify","commit","control")
            row["profile_ms"]={k:sum(float(m) for m in re.findall(r"^nxprof .*?\b"+k+r"=([0-9.]+)",log,re.M)) for k in phases}
        return row

def main():
    p=argparse.ArgumentParser()
    p.add_argument("solver",type=Path)
    p.add_argument("--previous",type=Path,required=True)
    p.add_argument("--length",type=int,default=8760)
    p.add_argument("--output",type=Path,required=True)
    p.add_argument("--method",choices=("rh95","bf","coil_aoaf"),required=True)
    args=p.parse_args(); exe=args.solver.resolve(strict=True)
    previous=args.previous.resolve(strict=True)
    rows=[]
    any_failure=False
    for i,case in enumerate(product(("mass","volume"),(1,2),(args.method,))):
        prepared=prepare(args.length,*case)
        a={}
        # Alternate all three uninstrumented runs on the same runner.
        order=("base","previous","head") if i%2==0 else ("head","previous","base")
        for mode in order:
            try:
                a[mode]=run(previous if mode=="previous" else exe,case,prepared,mode)
            except Exception as exc:
                a[mode]={"failure":str(exc)}
                print("DUCT_PTX_FAILURE",case,mode,str(exc),flush=True)
        if any("failure" in a[mode] for mode in a):
            for mode in a: a[mode].pop("states",None)
            row={"case":case,"length":args.length,**a}
            print("DUCT_PTX",json.dumps(row,allow_nan=False),flush=True)
            rows.append(row);args.output.write_text(json.dumps(rows,allow_nan=False,indent=2))
            any_failure=True
            continue
        diagnostic=run(exe,case,prepared,"head",True)
        old_diagnostic=run(previous,case,prepared,"previous",True)
        for mode,d in (("head",diagnostic),("previous",old_diagnostic)):
            for k in ("trials","accepted","active","profile_ms"): a[mode][k]=d[k]
        diff={k:float(abs(a["head"]["states"][k]-a["base"]["states"][k]).max()) for k in ("T","X")}
        prev_diff={k:float(abs(a["head"]["states"][k]-a["previous"]["states"][k]).max()) for k in ("T","X")}
        for mode in a: del a[mode]["states"]
        row={"case":case,"length":args.length,"diff":diff,"previous_diff":prev_diff,**a}
        print("DUCT_PTX",json.dumps(row,allow_nan=False),flush=True)
        rows.append(row);args.output.write_text(json.dumps(rows,allow_nan=False,indent=2))
        if not (diagnostic["active"]>0 and diff["T"]<.05 and diff["X"]<2e-6 and prev_diff["T"]<.05 and prev_diff["X"]<2e-6):
            any_failure=True
            print("DUCT_PTX_DIFFERENCE_FAILURE",row,flush=True)
    if any_failure: raise RuntimeError("At least one physical or convergence check failed; see individual cases")
if __name__=="__main__": main()
