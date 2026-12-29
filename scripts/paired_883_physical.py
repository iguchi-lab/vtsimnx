"""Validation only: paired AUTO fan MCP candidate vs fixed main; unchanged physical audit."""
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
    if root.name=="profile": env["VTSIMNX_AIRCON_PROFILE"]="1"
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
            return row, None
        usage = (root/"usage.txt").read_text().split()
        row.update(cpu_seconds=float(usage[1])+float(usage[2]), peak_rss_kib=int(usage[3]))
        m = meta["metrics"]
        if root.name=="profile":
            import collections
            profile=m["aircon_profile"]
            assert not profile["omitted"]
            counts=collections.Counter()
            previous={}
            for rec in profile["rows"]:
                units=rec[12] or []
                if rec[2]==8:
                    active=sum(u[10] for u in units)
                    changed=[u for u in units if u[14]&8]
                    signs=sorted(set("lower" if u[13]<u[9] else "higher" if u[13]>u[9] else "same" for u in changed))
                    counts[str((active,",".join(signs),len(changed),previous.get(rec[-1],-1)))]+=1
                previous[rec[-1]]=rec[2]
            row["counts"]=counts
        band=m.get("auto_band")
        if os.environ["OPERATION"]=="auto":
            assert band and 0 < band["steps"] <= m["solve_timesteps"] and band["attempts"] >= band["steps"]
        row["control_cost"]={key:m[key] for key in (
             "room_condensation_corrections","auto_band","outer_iterations","coupled_iterations","pressure_solve_calls",
             "aircon_recalc_total","aircon_on_off_recalc","aircon_capacity_recalc",
             "aircon_flow_adjust_recalc","aircon_supply_humidity_recalc",
             "pressure_ms","thermal_ms","humidity_ms","aircon_ms",
             "humidity_factorizes","humidity_pattern_analyzes") if key in m}
        if "auto_hvac" in m:
            row["control_cost"]["auto_hvac"]=m["auto_hvac"]
        if "hvac_final" in m:
            final=m["hvac_final"]
            assert final["steps"] == m["solve_timesteps"] == final["final_coupled"] + final["final_sequential"]
            if "auto_hvac" in m:
                assert all(m["auto_hvac"][k]==v for k,v in final.items())
            row["hvac_final"]=final
        row["steps"] = m["solve_timesteps"]
        row["completed"] = row["steps"] == 9168
        pressure_counts(m, require_no_ceres=True)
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
                         )
        # Entire non-time solver metrics and independent audits are compared below,
        # not just room temperature or annual electricity.
        semantic = dict(metrics=metrics_without_time(m),audit=a)
        common=dict(metrics={k:v for k,v in semantic["metrics"].items() if k!="hvac_final"},audit=a)
        row["common_sha256"]=hashlib.sha256(json.dumps(common,sort_keys=True,ensure_ascii=False,allow_nan=False).encode()).hexdigest()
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
gap=int(os.environ["GAP"])
binaries={key:Path(f"binaries/{key}/vtsimnx_solver").resolve(strict=True) for key in ("base","head")}
model=prepare(weather,system,grade,gap)
sim=model["simulation"]
sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=os.environ["TRANSPORT"]=="enthalpy"
sim.setdefault("log",{})["verbosity"]=0
operation=os.environ["OPERATION"]
if operation=="auto":
    for unit in model["nodes"]:
        if unit["type"]=="aircon":
            unit.pop("pre_temp",None)
            unit.update(heating_setpoint=20.,cooling_setpoint=27.,mode=[3]*9168,control_mode="temperature_priority")
for unit in model["nodes"]:
    if unit["type"]=="aircon":
        unit["ac_spec"].update(latent_method=method,bf=.15,bf_reference_flow_rate=.1,Ao=2.)
        print("FLEET",unit["key"],unit.get("model"),method,flush=True)
method+="-"+os.environ["TRANSPORT"]
data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
def series_diffs(path_a,path_b):
    def artifact(path):
        meta=json.loads((path/"out.json").read_bytes())
        return path/meta["artifact_dir"]
    a,b=artifact(path_a),artifact(path_b)
    schema_a=(a/"schema.json").read_bytes()
    schema_b=(b/"schema.json").read_bytes()
    assert schema_a==schema_b,"output schema mismatch"
    result={}
    for file in sorted(a.glob("*.f32.bin")):
        counterpart=b/file.name
        assert counterpart.is_file() and file.stat().st_size==counterpart.stat().st_size,(file.name,"size")
        if file.stat().st_size==0:
            result[file.name]=dict(max_abs=0.,rms=0.,changed=0,finite_mask_mismatch=0)
            continue
        aa=np.memmap(file,"<f4","r").reshape(9168,-1)[408:]
        bb=np.memmap(counterpart,"<f4","r").reshape(9168,-1)[408:]
        assert aa.shape==bb.shape,(file.name,"shape")
        finite_a=np.isfinite(aa)
        finite_b=np.isfinite(bb)
        mask=finite_a&finite_b
        diff=bb[mask].astype(float)-aa[mask].astype(float)
        d=dict(max_abs=float(np.max(np.abs(diff))) if diff.size else 0.,
               rms=float(np.sqrt(np.mean(diff**2))) if diff.size else 0.,
               changed=int(np.count_nonzero(diff)),finite_mask_mismatch=int((finite_a!=finite_b).sum()),
               changed_to_exact_zero=int(np.count_nonzero((aa[mask]>0)&(bb[mask]==0))),
               other_changed=int(np.count_nonzero((diff!=0)&~((aa[mask]>0)&(bb[mask]==0)))))
        if file.name in ("aircon.power.f32.bin","aircon.sensible_heat.f32.bin",
                         "aircon.latent_heat.f32.bin","aircon.reheat.f32.bin"):
            d.update(base_positive_kWh=float(np.maximum(aa[finite_a],0).sum(dtype=np.float64)/1000),
                     head_positive_kWh=float(np.maximum(bb[finite_b],0).sum(dtype=np.float64)/1000),
                     base_negative_kWh=float(np.minimum(aa[finite_a],0).sum(dtype=np.float64)/1000),
                     head_negative_kWh=float(np.minimum(bb[finite_b],0).sum(dtype=np.float64)/1000))
        result[file.name]=d
    assert len(result)
    return result

with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    rows={}
    order=["base","head"] if ((grade==4)==(system=="05p"))==(operation=="auto") else ["head","base"]
    for key in order:
        rows[key],_=run(model,data,binaries[key],root/key)
    # Alternate order on exactly the same input bytes and retain all times.
    for key in order:
        rows[key]["paired_times"]=[[rows[key][x] for x in ("wall_seconds","cpu_seconds","loop_seconds")]]
    for repeat in range(1,2):
        for key in order[::-1] if repeat%2 else order:
            with tempfile.TemporaryDirectory() as extra:
                r,_=run(model,data,binaries[key],Path(extra)/key)
                assert r["physical"] and all(r[x]==rows[key][x] for x in ("series_hashes","schema_sha256","semantic_sha256","balances","coil_W","unmet","power_kWh")), (key,repeat,r.get('error'))
                rows[key]["paired_times"].append([r[x] for x in ("wall_seconds","cpu_seconds","loop_seconds")])
    # Persist the audit before series comparison, so a comparison script
    # defect cannot erase the underlying completed runs.
    Path("pair-audits.json").write_text(json.dumps(rows,ensure_ascii=False,allow_nan=False,indent=2))
    diffs=series_diffs(root/"base",root/"head") if all(r["physical"] for r in rows.values()) else {}
result=dict(system=system,grade=grade,gap=gap,method=method,operation=operation,order=order,
            input_sha256=hashlib.sha256(data).hexdigest(),results=rows,series_diff=diffs)
Path("results.json").write_text(json.dumps(result,ensure_ascii=False,allow_nan=False,indent=2))
fields=("loop_seconds","wall_seconds","physical","completed","balances","power_kWh","unmet","peak_unmet","control_cost","error")
print("MCP_PAIRED",json.dumps(dict(system=system,grade=grade,method=method,operation=operation,
      results={k:{key:v.get(key) for key in fields} for k,v in rows.items()},
      selected_series={k:v for k,v in diffs.items() if k.startswith(("thermal.temperature","aircon.","humidity.x"))},
      changed_files=sum(v["changed"]>0 for v in diffs.values())),ensure_ascii=False,allow_nan=False),flush=True)
if not all(r["physical"] for r in rows.values()):raise SystemExit("Paired independent audit failed")
if any(v["finite_mask_mismatch"] for v in diffs.values()):raise SystemExit("Finite output mask mismatch")
for field in ("series_hashes","schema_sha256","balances","coil_W","unmet","power_kWh"):
    if rows["base"][field] != rows["head"][field]: raise SystemExit("Mismatch: "+field)
for field in ("room_condensation_corrections","outer_iterations","coupled_iterations","pressure_solve_calls","aircon_recalc_total"):
    if rows["base"]["control_cost"].get(field) != rows["head"]["control_cost"].get(field): raise SystemExit("Counter mismatch: "+field)
