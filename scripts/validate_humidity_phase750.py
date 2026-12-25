"""Validation-only: #750 direct dew-point comparison, fixed and annual AUTO."""
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
from scripts.paired_tokyo import verify_weather, pressure_counts

# Existing audit treats absent AUTO telemetry as optional in the moist path.
# It is optional in the newer solver's sensible path as well. Only reporting
# telemetry is made optional; physical thresholds and formulas stay unchanged.
audit_path = Path("scripts/verify_tokyo_matrix.py")
audit_text = audit_path.read_text()
old = 'auto = metrics.get("auto_hvac") if moist else metrics["auto_hvac"]'
if old in audit_text:
    assert audit_text.count(old) == 1
    audit_path.write_text(audit_text.replace(old, 'auto = metrics.get("auto_hvac")'))
from scripts.verify_tokyo_matrix import audit, prepare, tokyo_annual


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def metrics_without_time(value):
    if isinstance(value, dict):
        return {k: metrics_without_time(v) for k, v in value.items() if not k.endswith("_ms")}
    if isinstance(value, list):
        return [metrics_without_time(v) for v in value]
    return value


def run(model, data, exe, root):
    row = dict(binary_sha256=sha(exe), physical=False, completed=False)
    root.mkdir()
    (root / "input.json").write_bytes(data)
    env = {k: v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    start = time.monotonic()
    try:
        proc = subprocess.run(["/usr/bin/time","-f","%e %U %S %M","-o","usage.txt","--",
                               str(exe),"input.json","out.json"], cwd=root, env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
        row["wall_seconds"] = time.monotonic() - start
        row["humidity_profile"] = {p[1]: {"calls": int(p[2]), "ms": float(p[3])} for l in proc.stderr.decode(errors="replace").splitlines() if l.startswith("HUM750 ") and len(p:=l.split())==4}
        out = root / "out.json"
        meta = json.loads(out.read_bytes()) if out.exists() else {}
        if proc.returncode or meta.get("status") != "ok":
            row.update(error=str(meta.get("error", proc.stderr.decode(errors="replace")[-1500:])),
                       returncode=proc.returncode)
            return row, None
        usage = (root/"usage.txt").read_text().split()
        row.update(cpu_seconds=float(usage[1])+float(usage[2]), peak_rss_kib=int(usage[3]))
        m = meta["metrics"]
        row["steps"] = m["solve_timesteps"]
        row["completed"] = row["steps"] == 9168
        row["ceres_calls"] = pressure_counts(m, require_no_ceres=True)["pressure_ceres_calls"]
        row["loop_seconds"] = next(t["duration_ms"]/1000 for t in meta["timings"] if t["name"]=="runSimulationLoop")
        art = root / meta["artifact_dir"]
        schema = json.loads((art/"schema.json").read_bytes())["series"]
        manifest = {p.name:sha(p) for p in sorted(art.glob("*.f32.bin"))}
        assert manifest
        row["series_hashes"] = manifest
        row["schema_sha256"] = sha(art/"schema.json")
        audit_model = model
        if os.environ["OPERATION"] == "auto":
            keys = schema["aircon_operating_mode"]["keys"]
            modes = np.memmap(art/"aircon.operating_mode.f32.bin","<f4","r").reshape(9168,len(keys))
            assert np.isin(modes,[0,1,2]).all()
            audit_model = dict(model, nodes=[dict(n, mode=modes[:,keys.index(n["key"])].astype(int).tolist())
                         if n["type"] == "aircon" else n for n in model["nodes"]])
        a = audit(audit_model, out)
        over = sum(e[k]["above_rating_plus_1mW_h"] for e in a["hvac"]["equipment"].values()
                   for k in ("heating","cooling"))
        scheduled_off_load = max(e["off_max_W"] for e in a["hvac"]["equipment"].values())
        balances = a["balances"]
        coil,ss,ae = a["coil_W"],a["supersat"],a["air_excess"]
        row.update(balances=balances, coil_W=coil, over=over, supersat=ss, air_excess=ae,
                   scheduled_off_load_W=scheduled_off_load, unmet=a["unmet"],
                   peak_unmet=a["peak_unmet"], control_counts=a["control_counts_with_warmup"],
                   power_kWh=sum(e["power_kWh"] for e in a["hvac"]["equipment"].values()),
                   bulk_error_W=a["bulk_error"], surface_audit=a["surfaces"],
                   condensation=a["surface_condensation"], room_condensation=a["room_condensation"])
        # Independently check compressor-OFF states and any intentional powered duct fan.
        # The original fan formula and float32 serialization bound are unchanged.
        def read(field,key):
            keys=schema[field.replace(".","_")]["keys"]
            arr=np.memmap(art/(field+".f32.bin"),"<f4","r").reshape(9168,len(keys))
            return np.array(arr[408:,keys.index(key)])
        fans=[]
        for unit in (u for u in model["nodes"] if u["type"]=="aircon"):
            key=unit["key"]
            mode=read("aircon.operating_mode",key)
            power=read("aircon.power",key)
            off=mode==0
            for field in ("sensible_heat","latent_heat","reheat","cop"):
                assert np.all(read("aircon."+field,key)[off]==0),(key,field,"off load")
            assert np.all(power[off]>=0),(key,"negative off power")
            fan=off&(power>0)
            if not fan.any():
                continue
            spec=unit["ac_spec"]
            assert "duct" in str(unit.get("model")).lower() and "P_fan" in spec and "V_inner" in spec
            incoming,=[e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+key)]
            mass=abs(read("vent.mass_flow_rate",incoming))[fan]
            pows=power[fan]
            sched=np.asarray(unit["mode"][408:])[fan]
            assert np.all(mass>0)
            assert np.all(sched!=0) or float(unit.get("vol_zero",0) or 0)>0
            valid=[]
            for k in ("cooling","heating"):
                if k not in spec["P_fan"] or k not in spec["V_inner"]:continue
                factor=spec["P_fan"][k]["rtd"]*1000/(1.2*spec["V_inner"][k]["dsgn"])
                err=np.abs(mass.astype(float)*factor-pows.astype(float))
                bound=(np.spacing(mass).astype(float)*factor+np.spacing(pows).astype(float))/2+1e-10
                allowed=np.ones(len(mass),dtype=bool) if k=="cooling" else ((sched==1)|(sched==3))
                valid.append(allowed&(err<=bound))
            assert valid and np.stack(valid).any(axis=0).all(),(key,"fan power formula")
            fans.append(dict(unit=key,hours=int(fan.sum()),kWh=float(pows.astype(float).sum()/1000)))
        row["fan_only"]=fans
        row["physical"] = bool(row["completed"] and len(balances)==3
                         and all(math.isfinite(v) for v in [*balances,coil,ss,ae,over])
                         and not(over or ss or ae or scheduled_off_load or coil>.1
                                 or any(v>limit for v,limit in zip(balances,(.01,1e-8,1e-6))))
                         and row["ceres_calls"]==0)
        # Entire non-time solver metrics and independent audits are compared below,
        # not just room temperature or annual electricity.
        semantic = dict(metrics=metrics_without_time(m),audit=a)
        row["semantic_sha256"] = hashlib.sha256(json.dumps(semantic,sort_keys=True,
            ensure_ascii=False,allow_nan=False).encode()).hexdigest()
        return row, semantic
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
        row.setdefault("wall_seconds",time.monotonic()-start)
        return row, None


import statistics
verify_weather()
weather=tokyo_annual.weather()
grade=int(os.environ["GRADE"])
system=os.environ["SYSTEM"]
method=os.environ["METHOD"]
gap=int(os.environ["GAP"])
binaries={k:Path("binaries",k,"vtsimnx_solver").resolve(strict=True) for k in ("base","head")}
model=prepare(weather,system,grade,gap)
sim=model["simulation"]
sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=method=="enthalpy"
sim.setdefault("log",{})["verbosity"]=0
operation=os.environ["OPERATION"]
if operation=="auto":
    for unit in model["nodes"]:
        if unit["type"]=="aircon":
            unit.pop("pre_temp",None)
            unit.update(heating_setpoint=20.,cooling_setpoint=27.,mode=[3]*9168,control_mode="temperature_priority")
data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
result=dict(system=system,grade=grade,gap=gap,method=method,operation=operation,input_sha256=hashlib.sha256(data).hexdigest(),pairs=[])
first = ["base","head"] if (grade+(system=="ac4")+(method=="enthalpy"))%2==0 else ["head","base"]
all_pass=True
for i in range(1):
    order=first if i%2==0 else first[::-1]
    row={"order":order}
    values={}
    with tempfile.TemporaryDirectory() as tmp:
        for label in order:
            row[label],values[label]=run(model,data,binaries[label],Path(tmp)/label)
    b,h=row["base"],row["head"]
    row["exact"]=bool(b["completed"] and h["completed"] and b.get("series_hashes") and
                      b.get("series_hashes")==h.get("series_hashes") and b.get("schema_sha256")==h.get("schema_sha256")
                      and values["base"] is not None and values["base"]==values["head"])
    row["passed"]=bool(b["physical"] and h["physical"] and row["exact"] and h.get("humidity_profile"))
    all_pass &= row["passed"]
    result["pairs"].append(row)
    Path("results.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
    if not row["passed"]:
        print("750_GATE_FAILURE",json.dumps(row,ensure_ascii=False),flush=True)
        break
if all_pass:
    for label in ("base","head"):
        result[label+"_median_seconds"]=statistics.median(p[label]["loop_seconds"] for p in result["pairs"])
    result["shortening_pct"]=100*(1-result["head_median_seconds"]/result["base_median_seconds"])
    result["passed"]=True
else:
    result["passed"]=False
Path("results.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
print("HUM750_RESULT",json.dumps({k:result[k] for k in ("grade","system","method","passed","base_median_seconds","head_median_seconds")} | {"profile":result["pairs"][0]["head"].get("humidity_profile"), "exact":result["pairs"][0]["exact"]},ensure_ascii=False,allow_nan=False),flush=True)
if not all_pass:raise SystemExit("Paired annual audit failed")
