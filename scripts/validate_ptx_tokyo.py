"""#416 verification only: same tested binary, Tokyo weather, sequential vs reduced PTX.

The tested binary includes direct heating/cooling fleets, direct heating+HRV,
eligible duct heating, and duct cooling with noncondensing HRV. Unsupported topologies retain the normal solver. Uninstrumented timings are a single
alternating pair on the same runner. A separate verbose candidate measures use.
"""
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
from .paired_tokyo import verify_weather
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
    if mode in ("head","base"):
        env["VTSIMNX_BETA_MOIST_PT"]=MODE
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
    counts=Counter()
    if detailed:
        log=root/meta["artifact_dir"]/meta.get("log_file","solver.log")
        with log.open(errors="replace") as src:
            for line in src:
                if f"[beta-coupling] {MODE} accepted=" not in line: continue
                counts["trials"]+=1
                if "accepted=1" in line:
                    counts["accepted"]+=1
                    wet=re.search(r"wetRecoveryRows=(\d+)",line)
                    if wet and int(wet[1])>0:
                        counts["accepted_wet"]+=1
                        counts["wet_rows"]+=int(wet[1])
                    active=re.search(r"setpoints=(\d+)",line)
                    if active:
                        counts["accepted_active"]+=int(int(active[1])>0)
                        counts["active_coils"]+=int(active[1])
                        recovery=re.search(r"recoveryRows=(\d+)",line)
                        if int(active[1])>0 and recovery and int(recovery[1])>0:
                            counts["accepted_active_hrv"]+=1
                else:
                    counts["rejected"]+=1
                    why=re.search(r"rejection=(\S+)",line)
                    if why: counts["reject_"+why[1]]+=1
    return elapsed,out,dict(counts)
def compare(model, base, head):
    def artifacts(out):
        meta = json.loads(out.read_bytes())
        path = out.parent/meta["artifact_dir"]
        return path, json.loads((path/"schema.json").read_bytes())["series"]
    pa, sa = artifacts(base)
    pb, sb = artifacts(head)
    assert sa == sb, "Series schema differs"
    files = sorted(p.name for p in pa.glob("*.f32.bin"))
    assert files == sorted(p.name for p in pb.glob("*.f32.bin"))
    diffs = {}
    warmup = model["simulation"]["warmup"]["steps"]
    for name in files:
        if not (pa/name).stat().st_size:
            continue
        key = name.removesuffix(".f32.bin").replace(".", "_")
        keys = sa[key]["keys"]
        a = np.memmap(pa/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        b = np.memmap(pb/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        assert a.shape == b.shape and a.shape[0] == 8760
        largest, ss, col, hour = 0., 0., 0, 0
        for start in range(0,len(a),256):
            va, vb = a[start:start+256], b[start:start+256]
            assert np.isfinite(va).all() and np.isfinite(vb).all()
            delta = vb.astype(float)-va.astype(float)
            absd = abs(delta)
            k = np.unravel_index(absd.argmax(),absd.shape)
            if absd[k] > largest:
                largest, hour, col = float(absd[k]), start+int(k[0]), int(k[1])
            ss += float(np.square(delta).sum())
        result = {"max_abs": largest, "rmse": float(np.sqrt(ss/a.size)),
                  "max_key": keys[col], "evaluation_hour": hour}
        if key in ("thermal_temperature", "humidity_x"):
            rooms = {n["key"] for n in model["nodes"] if n.get("v",0)>0 and
                     all(n.get(k) for k in ("calc_p","calc_t","calc_x"))}
            cols = [keys.index(k) for k in sorted(rooms)]
            room_delta = b[:,cols].astype(float)-a[:,cols].astype(float)
            result["room_max_abs"] = float(abs(room_delta).max())
            result["room_rmse"] = float(np.sqrt(np.square(room_delta).mean()))
        if key in ("aircon_power","aircon_sensible_heat","aircon_latent_heat"):
            result["annual_total_base_kWh"] = float(a.sum(dtype=float)/1000)
            result["annual_total_head_kWh"] = float(b.sum(dtype=float)/1000)
        diffs[key] = result
    return diffs



def audit_hrv(model, out):
    from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa
    meta=json.loads(out.read_bytes())
    root=out.parent/meta["artifact_dir"]
    schema=json.loads((root/"schema.json").read_bytes())["series"]
    start=model["simulation"]["warmup"]["steps"]
    def series(name):
        keys=schema[name.replace(".","_")]["keys"]
        a=np.memmap(root/(name+".f32.bin"),"<f4","r").reshape(-1,len(keys))[start:]
        return {k:a[:,i].astype(float) for i,k in enumerate(keys)}
    t,x,m=series("thermal.temperature"),series("humidity.x"),series("vent.mass_flow_rate")
    branches=model["ventilation_branches"]
    def directed(a,b):
        value=np.zeros(8760)
        for edge in branches:
            sign=int(edge["source"]==a and edge["target"]==b)-int(edge["source"]==b and edge["target"]==a)
            if sign: value+=sign*m[edge["key"]]
        return value
    ledger={"devices":0,"forward_steps":0,"wet_outlet_steps":0,"max_heat_W":0.,
            "max_mass_kg_s":0.,"negative_drain_kg_s":0.,"supersat":0,"peak_RH":0.}
    for node in model["nodes"]:
        if node.get("type")!="hrv": continue
        spec=node["ac_spec"]
        oa,ra,sa,ea=node["outside_node"],node["in_node"],node["key"],spec["exhaust_node"]
        ms,me=directed(oa,sa),directed(ra,ea)
        ss,ee=directed(sa,node["set_node"]),directed(ea,spec.get("ea_node",oa))
        forward=(ms>0)&(me>0)
        ledger["devices"]+=1
        ledger["forward_steps"]+=int(forward.sum())
        if not forward.any(): continue
        ms,me,ss,ee=[v[forward] for v in (ms,me,ss,ee)]
        to,tr,ts,te=[t[k][forward] for k in (oa,ra,sa,ea)]
        xo,xr,xs,xe=[x[k][forward] for k in (oa,ra,sa,ea)]
        eta=float(spec.get("eta_x",0)) if spec.get("recovery")=="total" else 0.
        transfer=eta*np.minimum(ms,me)*(xr-xo)
        ds=ms*(xo-xs)+transfer
        de=me*(xr-xe)-transfer
        h=lambda T,X:1006*T+X*(2500800+1846*T)
        hl=lambda T:(1846+2366.8)*T
        heat=ms*(h(ts,xs)-h(to,xo))+me*(h(te,xe)-h(tr,xr))+ds*hl(ts)+de*hl(te)
        ledger["max_heat_W"]=max(ledger["max_heat_W"],float(abs(heat).max()))
        ledger["max_mass_kg_s"]=max(ledger["max_mass_kg_s"],float(abs(ms-ss).max()),float(abs(me-ee).max()))
        ledger["negative_drain_kg_s"]=max(ledger["negative_drain_kg_s"],float(max(0.,-ds.min(),-de.min())))
        ledger["wet_outlet_steps"]+=int((ds>1e-7).sum()+(de>1e-7).sum())
        for T,X in ((ts,xs),(te,xe)):
            rh=100*vapor_pressure_from_humidity_ratio_pa(X)/saturation_vapor_pressure_pa(T)
            if not np.isfinite(rh).all(): raise ValueError("nonfinite HRV outlet RH")
            ledger["supersat"]+=int((rh>100.).sum())
            ledger["peak_RH"]=max(ledger["peak_RH"],float(rh.max()))
    return ledger


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("base",type=Path)
    p.add_argument("head",type=Path)
    p.add_argument("--system",choices=("ac4","05p"),required=True)
    p.add_argument("--grade",type=int,choices=range(4,8),required=True)
    p.add_argument("--gap",type=float,choices=(0,.5,1,2,4,8),required=True)
    p.add_argument("--output",type=Path,required=True)
    args=p.parse_args()
    verify_weather()
    exe={k:getattr(args,k).resolve(strict=True) for k in ("base","head")}
    model=prepare(tokyo_annual.weather(),args.system,args.grade,args.gap)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=True
    model["simulation"].setdefault("log",{})["verbosity"]=0
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row={"case":f"{args.system}-{args.grade}-{args.gap:g}","input_sha256":hashlib.sha256(data).hexdigest(),
         "binary_sha256":{k:hashlib.sha256(v.read_bytes()).hexdigest() for k,v in exe.items()},
         "seconds":{},"audits":{},"counts":{}}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        outputs={}
        order=("base","head") if (args.grade+int(args.gap*2)+(args.system=="05p"))%2==0 else ("head","base")
        for mode in order:
            seconds,out,_=run(exe[mode],root/mode,model,mode)
            row["seconds"][mode]=seconds
            outputs[mode]=out
            a=audit(model,out)
            a["hrv"]=audit_hrv(model,out)
            row["audits"][mode]=a
            metrics=json.loads(out.read_bytes())["metrics"]
            row["counts"][mode]={k:metrics.get(k) for k in ("coupled_iterations","pressure_solve_calls","aircon_recalc_total")}
        row["differences"]=compare(model,outputs["base"],outputs["head"])
        _,verbose,row["trials"]=run(exe["head"],root/"verbose",model,"head",detailed=True)
        row["log_equivalent"]=all(v["max_abs"]==0 for v in compare(model,outputs["head"],verbose).values())
        args.output.parent.mkdir(parents=True,exist_ok=True)
        args.output.write_text(json.dumps(row,ensure_ascii=False,allow_nan=False,indent=1))
    compact={"case":row["case"],"seconds":row["seconds"],"trials":row["trials"],"counts":row["counts"],
             "differences":{k:v for k,v in row["differences"].items() if k.startswith(("aircon_","thermal_temperature","humidity_x"))}}
    failed=False
    for mode,a in row["audits"].items():
        over=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling"))
        compact[mode]={k:a[k] for k in ("supersat","air_excess","balances","unmet","peak_unmet","coil_W","hrv")}
        compact[mode]["over"]=over
        failed|=bool(over or a["supersat"] or a["air_excess"])
        failed|=any(v>limit for v,limit in zip(a["balances"],(.01,1e-8,1e-6))) or a["coil_W"]>.1
        hrv=a["hrv"]
        failed|=bool(hrv["supersat"] or hrv["negative_drain_kg_s"]>2e-9 or hrv["max_mass_kg_s"]>1e-6 or hrv["max_heat_W"]>.005)
    print("PTX_TOKYO",json.dumps(compact,ensure_ascii=False,allow_nan=False),flush=True)
    if args.system=="05p" and (row["trials"].get("accepted_active_hrv",0)==0 or row["audits"]["head"]["hrv"]["devices"]==0):
        raise RuntimeError("No accepted active duct/HRV coupled trial")
    if failed or not row.get("log_equivalent",True):
        raise RuntimeError("Physical audit or logging equivalence failed")

if __name__=="__main__":
    main()
