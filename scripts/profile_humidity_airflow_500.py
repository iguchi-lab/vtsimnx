"""Validation only: inspect the changed schedule regression on identical inputs."""
import json, hashlib, os, subprocess
from pathlib import Path
import numpy as np
from app.builder import build_config
from tests_py.test_humidistat_fan_network import fan_case
env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
results=[]
for method in ("rh95","bf_fixed","bf","coil_aoaf","none"):
    raw=fan_case(method)
    raw["nodes"][0].update(x=[0.018]*10,t=[27.0]*3+[30.0]*4+[27.0]*3)
    target=np.array([27.0]*4+[26.0]*6)
    raw["aircon"][0].update(pre_temp=target.tolist(),mode=["COOLING"]*8+["OFF","COOLING"])
    model=build_config(raw,output_path=None,add_surface=False,add_aircon=True,add_capacity=False,add_moisture_capacity=False)
    model["simulation"].setdefault("log",{})["verbosity"]=1
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    by={}
    for label in ("base","head"):
        folder=Path(f"{method}-{label}")
        folder.mkdir()
        (folder/"input.json").write_bytes(data)
        exe=Path(f"binaries/{label}/vtsimnx_solver").resolve()
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=folder,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE)
        out=json.loads((folder/"out.json").read_text())
        assert p.returncode==0 and out["status"]=="ok",out.get("error")
        art=folder/out["artifact_dir"]
        schema=json.loads((art/"schema.json").read_text())["series"]
        def read(field,key):
            binpath=art/(field.replace("_",".",1)+".f32.bin")
            return np.fromfile(binpath,"<f4").reshape(10,-1).astype(float)[:,schema[field]["keys"].index(key)]
        vals={key:read(field,node) for key,field,node in [
            ("room","thermal_temperature","room"),("tin","thermal_temperature","return"),("tout","thermal_temperature","AC"),
            ("xin","humidity_x","return"),("xout","humidity_x","AC"),("flow","vent_flow_rate","return->AC"),
            ("power","aircon_power","AC"),("qs","aircon_sensible_heat","AC"),
            ("ql","aircon_latent_heat","AC"),("cop","aircon_cop","AC"),("rh","aircon_room_rh","AC"),("mode","aircon_operating_mode","AC")]}
        vals["mass"]=1.2*vals["flow"] # volume-balance test uses fixed dry-air density
        vals["coilduty_signed"]=abs(vals["mass"])*1006*(vals["tin"]-vals["tout"])
        by[label]={k:x.tolist() for k,x in vals.items()}
    result={"method":method,"sha":hashlib.sha256(data).hexdigest(),"data":by}
    for i in range(10):
        print("STEP",method,i+1,"target",target[i],json.dumps({k:{f:round(x[i],8) for f,x in v.items()} for k,v in by.items()}))
    for label,vs in by.items():
        v={k:np.array(x) for k,x in vs.items()}
        active=np.arange(10)!=8
        report={"label":label,"max_reverse_W":float(np.maximum(0,-v["coilduty_signed"])[active].max(initial=0)),
                "max_temp_unmet":float((v["room"][active]-target[active]).max(initial=0)),
                "overcool":float((target[active]-v["room"][active]).max(initial=0)),
                "max_RH":float(v["rh"][active].max(initial=0)),
                "off_power":float(v["power"][8]),"off_flow":float(v["flow"][8]),"energy_Wh":float(v["power"].sum())}
        print("SCHEDULE_AUDIT",method,json.dumps(report))
        if label=="head":
            assert report["max_temp_unmet"] < 0.01 and report["overcool"] <= 2.001
            assert report["max_RH"] <= 60.15
            assert report["off_power"] == 0 and abs(report["off_flow"]) < 1e-4
            assert np.max((v["tout"]-v["tin"])[active],initial=0) <= 1.05e-4
    results.append(result)
Path("summary.json").write_text(json.dumps(results,indent=2))
