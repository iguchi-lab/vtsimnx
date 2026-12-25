"""Validate *prior* failure identity, not convergence."""
import hashlib,json,os,subprocess,tempfile
from pathlib import Path
from scripts.paired_tokyo import verify_weather
from scripts.verify_tokyo_matrix import prepare,tokyo_annual

def sha(p):
    with p.open("rb") as f:return hashlib.file_digest(f,"sha256").hexdigest()
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items() if not k.endswith("_ms")}
    if isinstance(x,list):return [clean(v) for v in x]
    return x

verify_weather()
model=prepare(tokyo_annual.weather(),"ac4",4,8)
sim=model["simulation"]
sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=False
sim.setdefault("log",{})["verbosity"]=0
sim.update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
row={"input_sha256":hashlib.sha256(data).hexdigest()}
assert row["input_sha256"]=="25257a4504ebc6b891191ea56d29d596e83f6cfce2fde1cfc80a8294918996c3",row
expected={"base":"20213a3c0bac0041b582c833f18ed43643fd2a40e4c174f5b472084eee30212f","head":"fcdcd59aabd98eb16afef7b99bc71fb6de2ef3b91e1fcdef5b77b7a78c2a1348"}
for label in ("head","base"):
    exe=Path("binaries",label,"vtsimnx_solver").resolve(strict=True)
    assert sha(exe)==expected[label]
    with tempfile.TemporaryDirectory() as td:
        root=Path(td)
        (root/"input.json").write_bytes(data)
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=root,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=1800,env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")})
        out=json.loads((root/"out.json").read_bytes())
        a=root/out["artifact_dir"]
        manifest={f.name:{"sha256":sha(f),"bytes":f.stat().st_size} for f in sorted(a.glob("*.f32.bin"))}
        g=dict(binary_sha256=sha(exe),returncode=p.returncode,metadata=clean({k:out[k] for k in ("status","error","error_code","index","pressure_diagnostics","timestep_retry_diagnostics","supersaturation") if k in out}),partial_series=manifest)
        if (a/"schema.json").exists():
            schema=json.loads((a/"schema.json").read_bytes())
            g["schema_sha256"]=sha(a/"schema.json")
            keys=schema["series"]["aircon_power"]["keys"]
            if "aircon.power.f32.bin" in manifest and keys:
                g["completed_steps"]=manifest["aircon.power.f32.bin"]["bytes"]//(4*len(keys))
        logs=set(root.rglob("*.log"))
        if out.get("log_file"):logs.add(root/out["log_file"])
        g["log_tails"]=[f.read_text(errors="replace").splitlines()[-30:] for f in sorted(logs) if f.is_file()]
        row[label]=g
        assert out["status"]=="error" and "Condensation did not converge" in out["error"],out
b,h=row["base"],row["head"]
row["same_error_and_diagnostics"]=b["metadata"]==h["metadata"]
row["same_partial_series"]=bool(b["partial_series"] and b["partial_series"]==h["partial_series"] and b.get("schema_sha256")==h.get("schema_sha256"))
row["same_completed_steps"]=bool(b.get("completed_steps",0)>0 and b.get("completed_steps")==h.get("completed_steps"))
Path("diagnostic.json").write_text(json.dumps(row,ensure_ascii=False,indent=2))
print(json.dumps(row,ensure_ascii=False),flush=True)
assert row["same_error_and_diagnostics"] and row["same_partial_series"] and row["same_completed_steps"]
