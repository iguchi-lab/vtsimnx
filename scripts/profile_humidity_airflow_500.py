"""Validation only: 500 summer hours from pinned Tokyo 2025, grade 4/6 05P."""
import collections
from datetime import datetime, timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time
import numpy as np
from scripts.paired_tokyo import verify_weather
from scripts.verify_tokyo_matrix import prepare, tokyo_annual

verify_weather()
grade = int(os.environ.get("GRADE", "6"))
model = prepare(tokyo_annual.weather(), "05p", grade, 1)
index = model["simulation"]["index"]
length = index["length"]
assert length == 9168, index
start = 408 + (datetime(2025, 7, 1)-datetime(2025, 1, 1)).days*24
n = 500
def slice_hours(v):
    if isinstance(v, dict):
        return {k:slice_hours(x) for k,x in v.items()}
    if isinstance(v, list):
        if len(v)==length and all(not isinstance(x,(dict,list)) for x in v):
            return v[start:start+n]
        return [slice_hours(x) for x in v]
    return v
model = slice_hours(model)
model["simulation"]["index"].update(start="2025-07-01T00:00:00", end=(datetime(2025,7,1)+timedelta(hours=n-1)).isoformat(), length=n)
model["simulation"].pop("warmup", None)
model["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = os.environ.get("TRANSPORT")=="enthalpy"
mode = os.environ["CONTROL"]
method = os.environ["METHOD"]
model["simulation"].setdefault("log", {})["verbosity"] = 0
units = [u for u in model["nodes"] if u.get("type")=="aircon"]
assert len(units)==1
for u in units:
    u.update(mode=[2]*n, pre_temp=[27.]*n, pre_rh=[60.]*n,
             control_mode=mode, max_overcooling=2.0)
    u["ac_spec"]["latent_method"] = method
    if method=="coil_aoaf": u["ac_spec"]["Ao"]=2.0
data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode()
raw = Path("summer-input.json")
raw.write_bytes(data)
results=[]
for label,exe in [("base",Path("binaries/base/vtsimnx_solver").resolve())]+([("head",Path("binaries/head/vtsimnx_solver").resolve())] if Path("binaries/head/vtsimnx_solver").exists() else []):
    for prof in (False,):
        folder=Path(f"run-{label}-{int(prof)}")
        folder.mkdir()
        (folder/"input.json").write_bytes(data)
        env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
        if prof: env["VTSIMNX_AIRCON_PROFILE"]="2"
        start_time=time.monotonic()
        p=subprocess.run([str(exe),"input.json","out.json"],cwd=folder,env=env,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=900)
        elapsed=time.monotonic()-start_time
        meta=json.loads((folder/"out.json").read_text())
        if p.returncode or meta.get("status")!="ok":
            print("FAIL",label,meta.get("error"),p.stderr[-2000:])
            # Keep running the other binary even when the baseline fails.
            diagnostic = dict(meta)
            diagnostic.pop("metrics", None)
            print("FAIL META", json.dumps(diagnostic, default=str)[:3000])
            partial = folder/meta.get("artifact_dir","missing")/"aircon.power.f32.bin"
            written = partial.stat().st_size//4 if partial.exists() else None
            print("ACCEPTED_STEPS",label,written)
            if prof:
                trace = folder/"trace.json"
                trace_model = json.loads(data)
                trace_model["simulation"]["log"]["verbosity"] = 2
                trace.write_text(json.dumps(trace_model, ensure_ascii=False))
                with (folder/"trace.log").open("wb") as log:
                    subprocess.run([str(exe),"trace.json","trace-out.json"], cwd=folder, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=900)
                for lp in [p for p in folder.rglob("*.log") if p.is_file()]:
                    lines=lp.read_text(errors="replace").splitlines()
                    print("TRACE",lp, "\n".join(lines[-35:])[-7000:])
                    for line in [l for l in lines if "humidistat:" in l][-12:]: print("LAST ONOFF", line)
                    for line in [l for l in lines if any(k in l for k in ("humidity search:", "airflow candidate", "latent_boundary", "時刻", "ステップ"))][-15:]: print("LAST CONTROL", line)
            results.append({"label":label,"profile":prof,"error":meta.get("error"),"seconds":elapsed,"accepted_steps":written})
            Path("summary.json").write_text(json.dumps(results,indent=2))
            break
        m=meta["metrics"]; assert m["solve_timesteps"]==n
        art=folder/meta["artifact_dir"]
        schema=json.loads((art/"schema.json").read_text())["series"]
        def read(field):
            files=field.replace("_", ".", 1)
            return np.memmap(art/(files+".f32.bin"),"<f4","r").reshape(n,-1).astype(float)
        fields={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in art.glob("*.f32.bin")}
        row={"label":label,"profile":prof,"seconds":elapsed,"input_sha256":hashlib.sha256(data).hexdigest(),"series":fields,
             "metrics":{k:v for k,v in m.items() if k in ("solve_timesteps","coupled_iterations","outer_iterations","pressure_solve_calls","aircon_recalc_total","humidity_factorizes","pressure_ms","thermal_ms","humidity_ms","aircon_ms","hvac_final")},
             "max_temperature_unmet":float(read("aircon_temperature_unmet").max()),
             "max_RH":float(read("aircon_room_rh").max()),
             "mean_RH":float(read("aircon_room_rh").mean()),
             "electricity_kWh":float(read("aircon_power").sum()/1000)}
        # Independent coil energy balance, equipment limit, fan-only
        # operating point and overcooling floor from exported time series.
        unit, = units
        key = unit["key"]
        def column(field, node):
            return read(field)[:,schema[field]["keys"].index(node)]
        edge, = [e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+key)]
        inlet = edge.split("->")[0]
        def h(node):
            t = column("thermal_temperature", node)
            return 1006*t + (2500800+1846*t)*column("humidity_x", node)
        q_s = column("aircon_sensible_heat", key)
        q_l = column("aircon_latent_heat", key)
        q_r = column("aircon_reheat", key)
        flow = column("vent_flow_rate", edge)
        mass = column("vent_mass_flow_rate", edge)
        q = q_s + q_l
        tin,tout = column("thermal_temperature",inlet),column("thermal_temperature",key)
        xin,xout = column("humidity_x",inlet),column("humidity_x",key)
        sensible_signed = abs(mass)*1006*(tin-tout)
        enthalpy_signed = abs(mass)*(h(inlet)-h(key))
        # The sensible-transport duct reports dry-air sensible and
        # temperature-dependent latent duty; enthalpy mode reports total
        # enthalpy difference. Keep both audits and the signed reverse duty.
        if model["simulation"]["coupling"]["moist_enthalpy_enabled"]:
            coil = np.maximum(0,enthalpy_signed)
        else:
            coil = np.maximum(0,sensible_signed)+abs(mass)*np.maximum(0,xin-xout)*(2500800-2366.8*tout)
        op = column("aircon_operating_mode", key)
        power = column("aircon_power", key)
        cop = column("aircon_cop", key)
        room_t = column("thermal_temperature", unit.get("set_node", "LD"))
        cooling = unit["ac_spec"]["Q"]["cooling"]
        q_max = 1000*next(cooling[k] for k in ("max","rtd","mid") if k in cooling)
        fan_power = 1000*unit["ac_spec"]["P_fan"]["cooling"]["rtd"]*(abs(mass)/1.2)/unit["ac_spec"]["V_inner"]["cooling"]["dsgn"]
        fan_only = (op==2)&(cop==0)&(power>0)
        active = op==2
        check = {"coil_balance_W": float(abs(coil-q)[op==2].max(initial=0)),
                 "enthalpy_difference_W": float(abs(abs(enthalpy_signed)-q)[q>0].max(initial=0)),
                 "reverse_sensible_W": float(np.maximum(0,-sensible_signed)[active].max(initial=0)),
                 "reverse_enthalpy_W": float(np.maximum(0,-enthalpy_signed)[active].max(initial=0)),
                 "reverse_sensible_h": int((active & (sensible_signed< -0.01)).sum()),
                 "reverse_temperature_K": float(np.maximum(0,tout-tin)[active].max(initial=0)),
                 "reverse_temperature_above_existing_band_h": int((active & (tout-tin > 1e-4+2*np.spacing(np.float32(np.max(abs(tout)))))).sum()),
                 "above_max_1mW": int((q>q_max+0.001).sum()),
                 "air_above_max_30mW": int((active & (coil>q_max+0.03)).sum()),
                 "off_load_W": float(q[op==0].max(initial=0)),
                 "reheat_W": float(q_r.max(initial=0)),
                 "floor_violation_h": int((active & (room_t<25-0.001)).sum()),
                 "min_room_on_C": float(room_t[active].min(initial=27)),
                 "fan_only_h": int(fan_only.sum()),
                 "fan_only_max_q_W": float(q[fan_only].max(initial=0)),
                 "fan_only_max_latent_W": float(q_l[fan_only].max(initial=0)),
                 "fan_only_max_dT_K": float(abs(column("thermal_temperature",key)-column("thermal_temperature",inlet))[fan_only].max(initial=0)),
                 "fan_only_power_error_W": float(abs(power-fan_power)[fan_only].max(initial=0))}
        # Largest reverse-load examples distinguish genuine heating in
        # cooling mode from a mistaken unsigned audit or zero flow.
        for i in np.argsort(np.where(active,np.maximum(0,-sensible_signed),0))[-3:][::-1]:
            if sensible_signed[i] >= -0.01: continue
            print("REVERSE_DUTY",label,json.dumps({"step":int(i+1),"T_in":float(tin[i]),"T_out":float(tout[i]),"x_in":float(xin[i]),"x_out":float(xout[i]),"mass":float(mass[i]),"Qs":float(q_s[i]),"Ql":float(q_l[i]),"power":float(power[i]),"cop":float(cop[i]),"room":float(room_t[i]),"mode":float(op[i])}),flush=True)
        row["physical_check"] = check
        row["control_check"] = {
            "mode_counts": {str(int(k)): int(v) for k,v in zip(*np.unique(op,return_counts=True))},
            "max_humidity_unmet": float(read("aircon_humidity_unmet").max()),
            "humidity_unmet_hours": int((read("aircon_humidity_unmet")>0.1).sum()),
            "temperature_unmet_hours": int((read("aircon_temperature_unmet")>0.1).sum()),
            "room_min": float(room_t.min()),
            "room_max": float(room_t.max()),
            "active_sensible_kWh": float(q_s.sum()/1000),
            "active_latent_kWh": float(q_l.sum()/1000),
        }
        print("PHYSICAL_CHECK",label,json.dumps(check),flush=True)
        from scripts.audit_standard_rooms import audit
        row["room_balances"] = np.max([np.abs(b).max(axis=1) for _, b in audit(model,folder/"out.json",start=1)],axis=0).tolist()
        if prof:
            profile=m["aircon_profile"]
            assert not profile["omitted"]
            count=collections.Counter()
            cost=collections.defaultdict(float)
            step_trials=collections.Counter()
            prev={}
            for vals in profile["rows"]:
                rec=dict(zip(profile["columns"],vals))
                step=rec["step_1based"]
                why=prev.get(step,"initial")
                count[why]+=1
                cost[why]+=rec["pass_ms"]
                if rec["exit"]=="humidity_search": step_trials[step]+=1
                prev[step]=rec["exit"]
            row.update(counts=dict(count),cost_ms=dict(cost),candidate_histogram=dict(collections.Counter(step_trials.get(i,0) for i in range(1,n+1))))
        results.append(row)
        Path("summary.json").write_text(json.dumps(results,indent=2))
        print("CASE_SUMMARY",json.dumps({k:v for k,v in row.items() if k!="series"}),flush=True)

a,b=[next((r for r in results if r["label"]==k and not r["profile"]),{}) for k in ("base","head")]
if "series" in a and "series" in b:
    diffs={}
    metas=[json.loads((Path(f"run-{k}-0")/"out.json").read_text()) for k in ("base","head")]
    roots=[Path(f"run-{k}-0")/m["artifact_dir"] for k,m in zip(("base","head"),metas)]
    assert set(a["series"])==set(b["series"])
    for name in a["series"]:
        aa,bb=[np.fromfile(root/name,"<f4").astype(float) for root in roots]
        assert aa.shape==bb.shape and np.array_equal(np.isfinite(aa),np.isfinite(bb))
        finite=np.isfinite(aa)
        diffs[name]={"equal":a["series"][name]==b["series"][name],"max_abs":float(np.max(np.abs(aa[finite]-bb[finite]),initial=0))}
    def load_series(root,name):
        return np.fromfile(root/(name+".f32.bin"),"<f4").reshape(n,-1)
    pa,pb=[load_series(root,"aircon.power") for root in roots]
    indices=np.argsort(np.abs(pa[:,0]-pb[:,0]))[-10:][::-1]
    for i in indices:
        row={"step":int(i+1)}
        for name in ("aircon.power","aircon.cop","aircon.sensible_heat","aircon.latent_heat","aircon.reheat","aircon.operating_mode","aircon.room_rh","aircon.humidity_unmet","aircon.temperature_unmet"):
            row[name]=[load_series(root,name)[i].tolist() for root in roots]
        keys=json.loads((roots[0]/"schema.json").read_text())["series"]
        for name in ("thermal.temperature","humidity.x"):
            cols=keys[name.replace(".","_")]["keys"]
            wanted=[j for j,k in enumerate(cols) if k in ("LD","全館空調","AC出口","AC入口")]
            row[name]={cols[j]:[float(load_series(root,name)[i,j]) for root in roots] for j in wanted}
        print("POWER_DIFF",json.dumps(row,ensure_ascii=False))
    report={"series_count":len(diffs),"diffs":diffs,"base_seconds":a["seconds"],"head_seconds":b["seconds"]}
    print("PAIRED",json.dumps(report))
    Path("paired.json").write_text(json.dumps(report,indent=2))

# Independent physical acceptance; retain original baseline errors and every measured residual.
assert "series" in b, ("head failed",b)
check=b["physical_check"]
assert check["coil_balance_W"] <= 0.1, check
assert check["reverse_temperature_above_existing_band_h"] == 0, check
assert check["above_max_1mW"] == 0 and check["floor_violation_h"] == 0, check
assert check["reheat_W"] == 0 and check["off_load_W"] == 0, check
assert check["fan_only_max_latent_W"] == 0, check
assert all(v <= limit for v,limit in zip(b["room_balances"],(.01,1e-8,1e-6))),b["room_balances"]
