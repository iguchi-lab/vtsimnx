"""Release validation: v2.4.0 vs post-#772, same input on one runner.
Differences are recorded separately from independent physical audit results.
"""
import hashlib, json, os, subprocess, tempfile, time
from pathlib import Path
import numpy as np
from scripts.paired_tokyo import verify_weather, pressure_counts
from scripts.verify_tokyo_matrix import prepare, tokyo_annual, audit

case=json.loads(os.environ["CASE"])
verify_weather()
mode,system,method,grade,gap=(case[k] for k in ("mode","system","method","grade","gap"))
model=prepare(tokyo_annual.weather(),system,grade,gap)
model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=method=="enthalpy"
model["simulation"].setdefault("log",{})["verbosity"]=0
if mode=="auto":
    for n in model["nodes"]:
        if n["type"]=="aircon":
            n.pop("pre_temp",None)
            n.update(heating_setpoint=20.,cooling_setpoint=27.,mode=[3]*9168,control_mode="temperature_priority")
data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
row=dict(case=case,input_sha256=hashlib.sha256(data).hexdigest(),runs={})
result=Path("release-pair.json")
def save():
    result.write_text(json.dumps(row,ensure_ascii=False,indent=2,allow_nan=False))
def files(art):
    out={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in art.glob("*.f32.bin")}
    out["schema.json"]=hashlib.sha256((art/"schema.json").read_bytes()).hexdigest()
    assert len(out)==30
    return out
def read(art,name):
    s=json.loads((art/"schema.json").read_bytes())["series"]
    keys=s[name.replace(".","_")]["keys"]
    return keys,np.memmap(art/(name+".f32.bin"),"<f4","r").reshape(9168,-1)
def energy(art):
    _,m=read(art,"aircon.operating_mode")
    e={}
    for name in ["aircon.power","aircon.sensible_heat","aircon.latent_heat"]:
        _,v=read(art,name)
        for code in (0,1,2):
            e[name+"/"+str(code)]=float(v[408:][m[408:]==code].sum(dtype=float))/1000
    return e
def run(label,root):
    root.mkdir()
    exe=Path("binaries",label,"vtsimnx_solver").resolve(strict=True)
    (root/"input.json").write_bytes(data)
    start=time.monotonic()
    with (root/"err.txt").open("wb") as err:
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=err,timeout=1800)
    info={"returncode":p.returncode,"wall_seconds":time.monotonic()-start,"physical_pass":False}
    row["runs"][label]=info
    out=root/"out.json"
    meta=json.loads(out.read_bytes()) if out.exists() else {}
    info.update(status=meta.get("status"),steps=meta.get("metrics",{}).get("solve_timesteps"))
    if p.returncode or info["status"]!="ok" or info["steps"]!=9168:
        info["error"]=(root/"err.txt").read_text(errors="replace")[-3500:]
        save()
        return None
    pressure_counts(meta["metrics"],require_no_ceres=True)
    info["loop_seconds"]=next(t["duration_ms"] for t in meta["timings"] if t["name"]=="simulation_total")/1000
    art=root/meta["artifact_dir"]
    info["files"]=files(art)
    a_model=model
    if mode=="auto":
        keys,m=read(art,"aircon.operating_mode")
        assert np.isin(m,[0,1,2]).all()
        a_model=dict(model,nodes=[dict(n,mode=m[:,keys.index(n["key"])].astype(int).tolist()) if n["type"]=="aircon" else n for n in model["nodes"]])
        if label=="head":
            assert "auto_stop_trial" not in meta["metrics"] and meta["metrics"]["auto_band"]["steps"]==9168
    try:
        a=audit(a_model,out)
        info.update(balances=a["balances"],supersat=a["supersat"],air_excess=a["air_excess"],
                    unmet=a["unmet"],peak_unmet=a["peak_unmet"],coil_W=a["coil_W"],
                    capacity_excess=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling")))
        assert all(abs(x)<=y for x,y in zip(a["balances"],(.01,1e-8,1e-6),strict=True)),a["balances"]
        assert info["supersat"]==info["air_excess"]==info["capacity_excess"]==0
        info["physical_pass"]=True
    except Exception as e:
        info["audit_error"]=str(e)
    info["annual_energy_kWh"]=energy(art)
    save()
    return art

with tempfile.TemporaryDirectory() as tmp:
    paths={}
    for label in (("base","head") if system=="05p" else ("head","base")):
        paths[label]=run(label,Path(tmp,label))
    a,b=paths["base"],paths["head"]
    if a is not None and b is not None:
        fa,fb=files(a),files(b)
        row["exact"]=fa==fb
        row["changed_files"]=[k for k in fa if fa[k]!=fb[k]]
        sa,sb=[json.loads((p/"schema.json").read_bytes())["series"] for p in (a,b)]
        assert sa==sb,"series schema mismatch"
        diffs={}
        for p in sorted(a.glob("*.f32.bin")):
            q=b/p.name
            assert p.stat().st_size==q.stat().st_size
            changed=0;max_abs=0.;nonfinite_changed=0
            if p.stat().st_size:
                x,y=np.memmap(p,"<f4","r"),np.memmap(q,"<f4","r")
                for i in range(0,len(x),1000000):
                    u,v=np.asarray(x[i:i+1000000],dtype=float),np.asarray(y[i:i+1000000],dtype=float)
                    for predicate in (np.isnan,np.isposinf,np.isneginf):
                        nonfinite_changed+=int(np.count_nonzero(predicate(u)!=predicate(v)))
                    mask=np.isfinite(u)&np.isfinite(v)
                    delta=np.abs(u[mask]-v[mask])
                    changed+=int(np.count_nonzero(delta))
                    max_abs=max(max_abs,float(delta.max(initial=0.)))
            diffs[p.name]=dict(changed=changed,max_abs=max_abs,nonfinite_changed=nonfinite_changed)
        row["series"]=diffs
        roomkeys=[n["key"] for n in model["nodes"] if n.get("v",0)>0 and all(n.get(k) for k in ("calc_p","calc_t","calc_x"))]
        keys,u=read(a,"thermal.temperature")
        _,v=read(b,"thermal.temperature")
        row["max_room_delta_K"]=float(np.abs(u[:,[keys.index(k) for k in roomkeys]].astype(float)-v[:,[keys.index(k) for k in roomkeys]]).max())
        row["annual_energy_delta_kWh"]={k:row["runs"]["head"]["annual_energy_kWh"][k]-v for k,v in row["runs"]["base"]["annual_energy_kWh"].items()}
        save()
    print("RELEASE_PAIR",json.dumps(row,ensure_ascii=False,allow_nan=False),flush=True)
    assert row["runs"]["head"]["physical_pass"],"new candidate failed independent audit or completion"
    assert all(v["nonfinite_changed"]==0 for v in row.get("series",{}).values()),"non-finite differences"
