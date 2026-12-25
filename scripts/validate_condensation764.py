"""Validation-only: #764 paired annual physical audit (same gates as #659)."""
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
        out = root / "out.json"
        meta = json.loads(out.read_bytes()) if out.exists() else {}
        if proc.returncode or meta.get("status") != "ok":
            row.update(error=str(meta.get("error", proc.stderr.decode(errors="replace")[-1500:])),
                       returncode=proc.returncode)
            if meta.get("artifact_dir"):
                art = root / meta["artifact_dir"]
                if (art/"schema.json").exists():
                    keys=json.loads((art/"schema.json").read_bytes())["series"]["aircon_power"]["keys"]
                    series=art/"aircon.power.f32.bin"
                    if series.exists() and keys:
                        row["steps"]=series.stat().st_size//(4*len(keys))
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
        a = audit(model, out)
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
                allowed=np.ones(len(mass),dtype=bool) if k=="cooling" else sched==1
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


verify_weather()
weather=tokyo_annual.weather()
grade=int(os.environ["GRADE"])
system=os.environ["SYSTEM"]
method=os.environ["METHOD"]
density=os.environ["DENSITY"]
part=int(os.environ["PART"])
gaps=[8 if grade==4 else 0] if density=="moist" else [1]
binaries={k:Path("binaries",k,"vtsimnx_solver").resolve(strict=True) for k in ("base","head")}
failed=[]
for index,gap in enumerate(gaps):
    model=prepare(weather,system,grade,gap)
    sim=model["simulation"]
    sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=method=="enthalpy"
    sim.setdefault("log",{})["verbosity"]=0
    if density=="moist":
        sim.update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    row=dict(system=system,grade=grade,gap=gap,method=method,density=density,
             input_sha256=hashlib.sha256(data).hexdigest())
    parity=grade+part+index+(system=="ac4")+(method=="enthalpy")
    order=["base","head"] if parity%2==0 else ["head","base"]
    row["order"]=order
    values={}
    target = (system,grade,gap,method,density)==("ac4",4,8,"sensible","moist")
    expected_sha=os.environ.get("EXPECTED_INPUT_SHA")
    if target and expected_sha:
        assert row["input_sha256"]==expected_sha,row
    if target:
        Path("target-input.json").write_bytes(data)
    with tempfile.TemporaryDirectory() as tmp:
        for label in order:
            row[label],values[label]=run(model,data,binaries[label],Path(tmp)/label)
        if row["base"]["completed"] and row["head"]["completed"]:
            def artifact(label):
                root=Path(tmp)/label
                return root/json.loads((root/"out.json").read_bytes())["artifact_dir"]
            if row["base"].get("schema_sha256")==row["head"].get("schema_sha256"):
                row["series_max_abs_difference"]={}
                for field in ("thermal.temperature","humidity.x","aircon.power","vent.mass_flow_rate"):
                    a,b=(artifact(k)/(field+".f32.bin") for k in ("base","head"))
                    if a.exists() and b.exists() and a.stat().st_size==b.stat().st_size:
                        x,y=(np.memmap(p,"<f4","r") for p in (a,b))
                        row["series_max_abs_difference"][field]=float(np.max(np.abs(x.astype(float)-y.astype(float)),initial=0))
    b,h=row["base"],row["head"]
    row["changed_series"]=sorted(k for k in b.get("series_hashes",{}).keys()|h.get("series_hashes",{}).keys()
                            if b.get("series_hashes",{}).get(k)!=h.get("series_hashes",{}).get(k))
    row["exact"]=bool(b["completed"] and h["completed"] and b.get("series_hashes")
                      and not row["changed_series"] and b.get("schema_sha256")==h.get("schema_sha256")
                      and values["base"] is not None and values["base"]==values["head"])
    expected_prior_failure = target and not b["completed"] and b.get("steps")==6358 and "Condensation did not converge" in b.get("error","")
    # Unchanged branches must retain exact output; the modified sensible/moist-density
    # branch may differ and is reviewed against the same physical gates.
    row["passed"]=bool(h["physical"] and (b["physical"] or expected_prior_failure) and
        (row["exact"] or (density=="moist" and method=="sensible")))
    if b.get("power_kWh") and h.get("power_kWh") is not None:
        row["power_difference_pct"]=100*(h["power_kWh"]/b["power_kWh"]-1)
    if b.get("loop_seconds") and h.get("loop_seconds"):
        row["loop_shortening_pct"]=100*(1-h["loop_seconds"]/b["loop_seconds"])
    line=json.dumps(row,ensure_ascii=False,allow_nan=False)
    with open("results.jsonl","a",encoding="utf8") as out:out.write(line+"\n")
    print("CONDENSATION764_COMPARISON",line,flush=True)
    if not row["passed"]:failed.append((system,grade,gap,method,density))
if failed:raise SystemExit(f"Annual gate failures: {failed}")
