"""Compare KLU, previous Eigen candidate, and corrected candidate, same input/runner.
Keep the previous strict comparison and physical gates separate. Report all
numeric deltas even when cross-backend roundoff comparison fails.
"""
import hashlib
import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import time
from unittest.mock import patch

import numpy as np
from scripts.paired_tokyo import verify_weather, pressure_counts
from scripts.verify_tokyo_matrix import prepare, tokyo_annual, audit

helpers = runpy.run_path(".github/validation/658-cross-check.py")
def run(case):
    mode, system, method, grade, gap = (case[k] for k in ("mode","system","method","grade","gap"))
    if mode == "nohvac":
        import vtsimnx as vt
        with patch.object(vt.standard_house,"aircon",{"ac4":[]}):
            model=prepare(tokyo_annual.weather(),"ac4",grade,gap)
        assert not any(n.get("type")=="aircon" for n in model["nodes"])
    else:
        model=prepare(tokyo_annual.weather(),system,grade,gap)
    if method=="enthalpy" or mode=="auto":
        model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=method=="enthalpy"
    model["simulation"].setdefault("log",{})["verbosity"]=0
    if mode=="auto":
        for n in model["nodes"]:
            if n["type"]=="aircon":
                n.pop("pre_temp",None)
                n.update(heating_setpoint=20.,cooling_setpoint=27.,mode=[3]*9168,control_mode="temperature_priority")
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row=dict(case=case,input_sha256=hashlib.sha256(data).hexdigest(),runs=[])
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    order=["base","previous","head"] if system=="05p" else ["head","previous","base"]
    # Counterbalance the timing for the representative G4/G6 gap=1 cases.
    if grade in (4,6) and gap==1:
        order+=list(reversed(order))
    with tempfile.TemporaryDirectory() as tmp:
        paths={}
        for i,label in enumerate(order):
            root=Path(tmp,str(i))
            root.mkdir()
            exe=Path("binaries",label,"vtsimnx_solver").resolve(strict=True)
            (root/"input.json").write_bytes(data)
            start=time.monotonic()
            with (root/"err.txt").open("wb") as err:
                p=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                                 stdout=subprocess.DEVNULL,stderr=err,timeout=1200)
            if p.returncode:
                print("FAILED",case,label,(root/"err.txt").read_text(errors="replace")[-3000:],flush=True)
                raise RuntimeError(f"{label} exit {p.returncode}")
            elapsed=time.monotonic()-start
            out=root/"out.json"
            meta=json.loads(out.read_bytes())
            assert meta["status"]=="ok" and meta["metrics"]["solve_timesteps"]==9168
            pressure_counts(meta["metrics"],require_no_ceres=True)
            art=root/meta["artifact_dir"]
            def hashes(a):
                fs={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in a.glob("*.f32.bin")}
                fs["schema.json"]=hashlib.sha256((a/"schema.json").read_bytes()).hexdigest()
                assert len(fs)==30
                return fs
            files=hashes(art)
            if label in paths:
                assert files==hashes(paths[label]),("same runner not repeatable",case,label)
            audit_model=model
            if mode=="auto":
                schema=json.loads((art/"schema.json").read_bytes())["series"]
                keys=schema["aircon_operating_mode"]["keys"]
                modes=np.memmap(art/"aircon.operating_mode.f32.bin",dtype="<f4",mode="r").reshape(9168,len(keys))
                assert np.isin(modes,[0,1,2]).all()
                audit_model=dict(model)
                audit_model["nodes"]=[dict(n,mode=modes[:,keys.index(n["key"])].astype(int).tolist())
                                     if n["type"]=="aircon" else n for n in model["nodes"]]
                assert "auto_stop_trial" not in meta["metrics"] and meta["metrics"]["auto_band"]["steps"]==9168
            if mode=="nohvac":
                from scripts import audit_standard_rooms, audit_room_condensation, audit_surface_condensation
                rooms=[n["key"] for n in model["nodes"] if n.get("v",0)>0 and all(n.get(k) for k in ("calc_p","calc_t","calc_x"))]
                balances=np.max([abs(v).max(axis=1) for _,v in audit_standard_rooms.audit(model,out,rooms)],axis=0).tolist()
                bulk=audit_room_condensation.audit(model,out)
                audit_surface_condensation.audit(model,out)
                res=dict(balances=balances,supersat=sum(n["above_100_h"] for n in bulk["nodes"].values()),air_excess=0,hvac={"equipment":{}})
            else:
                res=audit(audit_model,out)
            helpers["physical"](res)
            row["runs"].append(dict(label=label,wall_seconds=elapsed,loop_seconds=next(t["duration_ms"] for t in meta["timings"] if t["name"]=="simulation_total")/1000,
                                    balances=res["balances"],unmet=res.get("unmet"),peak_unmet=res.get("peak_unmet"),
                                    metrics={k:v for k,v in meta["metrics"].items() if isinstance(v,(int,float)) and (k.endswith("_ms") or k.startswith("thermal_") or k in ("aircon_recalc_total","coupled_iterations"))}))
            paths[label]=art
        a,b=paths["base"],paths["head"]
        fa,fb=hashes(a),hashes(b)
        assert fa["schema.json"]==fb["schema.json"]
        row["changed_files"]=[k for k in fa if fa[k]!=fb[k]]
        row["exact"]=not row["changed_files"]
        row["previous_vs_head_exact"]=hashes(paths["previous"])==fb
        row["previous_vs_head_changed_files"]=[k for k,v in hashes(paths["previous"]).items() if v!=fb[k]]
        row["series"]={}
        for p in sorted(a.glob("*.f32.bin")):
            q=b/p.name
            assert p.stat().st_size==q.stat().st_size
            if not p.stat().st_size:
                row["series"][p.name]=dict(changed=0,max_abs=0.)
                continue
            x,y=np.memmap(p,dtype="<f4",mode="r"),np.memmap(q,dtype="<f4",mode="r")
            max_abs=0.
            changed=0
            for start in range(0,len(x),1000000):
                u,v=np.asarray(x[start:start+1000000],dtype=float),np.asarray(y[start:start+1000000],dtype=float)
                for predicate in (np.isnan,np.isposinf,np.isneginf):
                    assert np.array_equal(predicate(u),predicate(v)),(case,p.name,"nonfinite mismatch")
                mask=np.isfinite(u)
                delta=np.abs(u[mask]-v[mask])
                max_abs=max(max_abs,float(delta.max(initial=0.)))
                changed+=int(np.count_nonzero(delta))
            row["series"][p.name]=dict(changed=changed,max_abs=max_abs)
        if mode!="nohvac":
            row["changed_mode_steps"]=row["series"]["aircon.operating_mode.f32.bin"]["changed"]
            if row["changed_mode_steps"]==0:
                diffs,energy=helpers["compare_series"](a,b)
                row["roundoff_check"]=all(v["max_bound_ratio"]<=1. for v in diffs.values()) and energy<=.001
                row["max_annual_unit_mode_energy_delta_kWh"]=energy
                row["max_bound_ratio"]=max(v["max_bound_ratio"] for v in diffs.values())
            else:
                row["roundoff_check"]=False
        row["means"]={label:float(np.mean([r["loop_seconds"] for r in row["runs"] if r["label"]==label])) for label in paths}
        print("FINAL658",json.dumps(row,ensure_ascii=False),flush=True)
        return row

if __name__=="__main__":
    verify_weather()
    case=json.loads(os.environ["CASE"])
    cases=[dict(case,gap=g) for g in case["gaps"]] if case["mode"]=="fixed" else [case]
    rows=[]
    failures=[]
    for c in cases:
        try:
            row=run(c)
            rows.append(row)
        except (AssertionError,RuntimeError) as e:
            failures.append(dict(case=c,error=str(e)))
            print("CASE_FAILURE",json.dumps(failures[-1]),flush=True)
        Path("final658.json").write_text(json.dumps(dict(rows=rows,failures=failures),ensure_ascii=False,indent=2))
    assert not failures,failures
    assert all(row["previous_vs_head_exact"] for row in rows), "cache reuse changed output relative to prior Eigen candidate"
    # Preserve the strict gate; this does not relax solver or physical thresholds.
    assert all(row.get("roundoff_check",True) and row.get("changed_mode_steps",0)==0 for row in rows),"cross-backend numeric comparison needs review"
