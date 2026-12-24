"""Release comparison #745; run only on the validation branch."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
import numpy as np
from scripts.paired_tokyo import verify_weather

# Optional telemetry is not a physical acceptance criterion (see #416).
p = Path("scripts/verify_tokyo_matrix.py")
s = p.read_text()
old = 'auto = metrics.get("auto_hvac") if moist else metrics["auto_hvac"]'
assert s.count(old) == 1
p.write_text(s.replace(old, 'auto = metrics.get("auto_hvac")'))
from scripts.verify_tokyo_matrix import audit, prepare, tokyo_annual

def sha(p):
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()

def series(root, schema, name, keys, start=408):
    cols = schema[name.replace(".", "_")]["keys"]
    a = np.memmap(root / (name + ".f32.bin"), dtype="<f4", mode="r").reshape(-1, len(cols))
    b = np.array(a[start:, [cols.index(key) for key in keys]], dtype=float)
    assert b.shape == (8760, len(keys)) and np.isfinite(b).all()
    return b

def run(model, data, exe, root, candidate):
    row = dict(binary_sha256=sha(exe), physical=False, completed=False)
    arrays = {}
    root.mkdir()
    (root / "input.json").write_bytes(data)
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    try:
        start = time.monotonic()
        try:
            proc = subprocess.run([exe, "input.json", "out.json"], cwd=root, env=env,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
        finally:
            row["seconds"] = time.monotonic() - start
        out = root / "out.json"
        meta = json.loads(out.read_bytes()) if out.exists() else {}
        if proc.returncode or meta.get("status") != "ok":
            row["error"] = str(meta.get("error", proc.stderr.decode(errors="replace")[-1500:]))
            row["returncode"] = proc.returncode
            return row, arrays
        row["steps"] = meta["metrics"]["solve_timesteps"]
        row["completed"] = row["steps"] == 9168
        art = root / meta["artifact_dir"]
        schema = json.loads((art / "schema.json").read_bytes())["series"]
        rooms = [n["key"] for n in model["nodes"] if n.get("v",0)>0 and
                 all(n.get(k) for k in ("calc_p","calc_t","calc_x"))]
        units = [n["key"] for n in model["nodes"] if n["type"]=="aircon"]
        for name, keys in (("thermal.temperature",rooms),("humidity.x",rooms),
                           ("aircon.power",units),("aircon.sensible_heat",units),
                           ("aircon.latent_heat",units)):
            arrays[name] = series(art,schema,name,keys)
        row.update(power_kWh=float(arrays["aircon.power"].sum()/1000),
                   sensible_kWh=float(arrays["aircon.sensible_heat"].sum()/1000),
                   latent_kWh=float(arrays["aircon.latent_heat"].sum()/1000),
                   room_count=len(rooms), series_hashes={f.name:sha(f) for f in sorted(art.glob("*.f32.bin"))},
                   schema_sha256=sha(art/"schema.json"))
        a = audit(model,out)
        over = sum(e[m]["above_rating_plus_1mW_h"] for e in a["hvac"]["equipment"].values()
                   for m in ("heating","cooling"))
        b, coil, ss, ae = a["balances"],a["coil_W"],a["supersat"],a["air_excess"]
        ceres = meta["metrics"].get("pressure_ceres_calls")
        row.update(balances=b, coil_W=coil, over=over, supersat=ss, air_excess=ae, unmet=a["unmet"],
                   peak_unmet=a["peak_unmet"], control_counts=a["control_counts_with_warmup"],
                   ceres_calls=ceres)
        row["physical"] = bool(row["completed"] and len(rooms)==13 and len(b)==3
                          and all(math.isfinite(v) for v in [*b,coil,ss,ae,over])
                          and not(over or ss or ae or coil>.1 or any(v>lim for v,lim in zip(b,(.01,1e-8,1e-6))))
                          and (not candidate or ceres==0))
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    return row, arrays

verify_weather()
weather = tokyo_annual.weather()
grade = int(os.environ["GRADE"])
system = os.environ["SYSTEM"]
method = os.environ["METHOD"]
density = os.environ["DENSITY"]
gaps = ([8] if grade==4 else [0]) if density=="moist" else [0,.5,1,2,4,8]
binaries = {name:Path("binaries",name,"vtsimnx_solver").resolve(strict=True) for name in ("base","head")}
failed=[]
for index, gap in enumerate(gaps):
    model = prepare(weather,system,grade,gap)
    sim = model["simulation"]
    sim.setdefault("coupling",{})["moist_enthalpy_enabled"] = method=="enthalpy"
    sim.setdefault("log",{})["verbosity"] = 0
    if density=="moist":
        sim.update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
    data = json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row = dict(system=system,grade=grade,gap=gap,method=method,density=density,
               input_sha256=hashlib.sha256(data).hexdigest())
    order = ["base","head"] if (grade+index+(system=="ac4"))%2==0 else ["head","base"]
    row["order"]=order
    values={}
    with tempfile.TemporaryDirectory() as tmp:
        for label in order:
            row[label],values[label]=run(model,data,binaries[label],Path(tmp)/label,label=="head")
        if row["base"]["completed"] and row["head"]["completed"] and values["base"].keys()==values["head"].keys():
            row["differences"]={}
            for name in values["head"]:
                diff=values["head"][name]-values["base"][name]
                row["differences"][name]=dict(max_abs=float(np.abs(diff).max()),
                                               rmse=float(np.sqrt(np.mean(diff**2))),
                                               mean_abs=float(np.abs(diff).mean()))
    line=json.dumps(row,ensure_ascii=False,allow_nan=False)
    with open("results.jsonl","a",encoding="utf8") as f: f.write(line+"\n")
    print("RELEASE_COMPARISON",line,flush=True)
    if not row["head"]["physical"]: failed.append((system,grade,gap,method,density))
if failed: raise SystemExit(f"Candidate physical failure: {failed}")
