"""Validation-only: pair release, traced legacy route, and strict no-legacy entry."""
import argparse
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import shutil
import tempfile
import time

import numpy as np
from app.builder import build_config
from scripts.paired_tokyo import verify_weather
from scripts import verify_tokyo_matrix as tokyo
from scripts import verify_humidity_annual as annual
from scripts.audit_standard_rooms import audit as room_audit


def dump(model):
    return json.dumps(model, ensure_ascii=False, allow_nan=False).encode()


def sha_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def sliced(v, length, start, n):
    if isinstance(v, dict):
        return {k: sliced(x, length, start, n) for k,x in v.items()}
    if isinstance(v, list):
        if len(v) == length and all(not isinstance(x, (list, dict)) for x in v):
            return v[start:start+n]
        return [sliced(x, length, start, n) for x in v]
    return v


def tokyo_cases(grade, transport):
    verify_weather()
    weather = tokyo.tokyo_annual.weather()
    for op in ("fixed", "auto", "summer"):
        pairs = (("05p","bf"), ("05p","coil_aoaf")) if op == "summer" else (
            ("05p","std"), ("ac4","std"), ("ac4","bf"), ("ac4","coil_aoaf"))
        for system, method in pairs:
            model = tokyo.prepare(weather, system, grade, 1)
            sim = model["simulation"]
            if op == "summer":
                length = sim["index"]["length"]
                assert length == 9168
                start = 408 + (datetime(2025,7,1)-datetime(2025,1,1)).days*24
                model = sliced(model, length, start, 500)
                sim = model["simulation"]
                sim["index"].update(start="2025-07-01T00:00:00",
                    end=(datetime(2025,7,1)+timedelta(hours=499)).isoformat(), length=500)
                sim.pop("warmup", None)
            sim.setdefault("coupling", {})["moist_enthalpy_enabled"] = transport == "enthalpy"
            sim.setdefault("log", {})["verbosity"] = 0
            for unit in model["nodes"]:
                if unit["type"] != "aircon":
                    continue
                if op == "summer":
                    unit.update(mode=[2]*500, pre_temp=[27.]*500, pre_rh=[60.]*500,
                        control_mode="humidity_priority", max_overcooling=2.0)
                    unit["ac_spec"]["latent_method"] = method
                    if method == "coil_aoaf":
                        unit["ac_spec"]["Ao"] = 2.0
                else:
                    if op == "auto":
                        unit.pop("pre_temp", None)
                        unit.update(heating_setpoint=20., cooling_setpoint=27., mode=[3]*9168,
                            control_mode="temperature_priority")
                    if method != "std":
                        unit["ac_spec"].update(latent_method=method, bf=.15,
                            bf_reference_flow_rate=.1, Ao=2.)
            yield f"{op}-{grade}-{transport}-{system}-{method}", model, op


def humidity_annual_cases(grade, transport):
    """Seasonal prescribed operation on the actual pinned annual weather."""
    verify_weather()
    weather=tokyo.tokyo_annual.weather()
    for method in ("bf","coil_aoaf"):
        model=tokyo.prepare(weather,"05p",grade,1)
        sim=model["simulation"]
        sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=transport=="enthalpy"
        sim.setdefault("log",{})["verbosity"]=0
        unit,=(u for u in model["nodes"] if u["type"]=="aircon")
        unit.update(control_mode="humidity_priority",pre_rh=[60.]*sim["index"]["length"],max_overcooling=2.)
        unit["ac_spec"]["latent_method"]=method
        if method=="coil_aoaf":
            unit["ac_spec"]["Ao"]=2.
        yield f"humidity-year-{grade}-{transport}-{method}",model,"humidity-year"


def surface_audit(unit, mass, tin, tout, xin, active):
    """Independent f32 surface reconstruction, not an engine tolerance change."""
    from vtsimnx.archenv.archenv import humidity_ratio_from_rh
    spec=unit["ac_spec"]
    active=active & (mass>0) & (tin>tout)
    m,ti,to,xi=mass[active],tin[active],tout[active],xin[active]
    flow=m/1.2
    if spec["latent_method"]=="bf":
        bf=np.clip(spec.get("bf",spec.get("BF",spec.get("bypass_factor",.1))),0,.99)
        ref=spec.get("bf_reference_flow_rate") or spec.get("V_inner",{}).get("cooling",{}).get("rtd")
        if ref and spec.get("bf_flow_correction",True) and bf>0.:
            bf=np.exp(np.log(bf)*ref/flow)
        tc=ti-(ti-to)/np.maximum(1-bf,1e-12)
    else:
        kx=np.maximum(0.,.037*np.log(flow/spec.get("Af",.133))+.0637)
        xs=.5*(xi+np.minimum(xi,humidity_ratio_from_rh(np.maximum(-80.,to),100.)))
        alpha=kx*(1006+1846*xs)
        tc=np.where(alpha>0,.5*(ti+to)-m*1006*(ti-to)/(alpha*spec.get("Ao",4.84)),to)
    lower=unit.get("min_coil_temperature",5.)
    return {"active_surface_h":int(active.sum()),"min_surface_C":float(tc.min()) if len(tc) else None,
            "below_surface_floor_0p001K":int((tc<lower-.001).sum()),
            "at_surface_floor_0p001K":int((abs(tc-lower)<=.001).sum())}


def audit_humidity_year(model, output, root, schema):
    n=model["simulation"]["index"]["length"]
    start=model["simulation"]["warmup"]["steps"]
    unit,=(u for u in model["nodes"] if u["type"]=="aircon")
    key=unit["key"]
    col=lambda field,k=key:series(root,schema,field,n,k)
    op=col("aircon.operating_mode").astype(int)
    actual=dict(model,nodes=[dict(u,mode=op.tolist()) if u["key"]==key else u for u in model["nodes"]])
    a=tokyo.audit(actual,output)
    over=sum(e[k]["above_rating_plus_1mW_h"] for e in a["hvac"]["equipment"].values() for k in ("heating","cooling"))
    off=max(e["off_max_W"] for e in a["hvac"]["equipment"].values())
    edge,=[e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+key)]
    inlet=edge.split("->")[0]
    mass=abs(col("vent.mass_flow_rate",edge))[start:]
    tin,tout,xin=col("thermal.temperature",inlet)[start:],col("thermal.temperature")[start:],col("humidity.x",inlet)[start:]
    cool=op[start:]==2
    roomT=col("thermal.temperature",unit["set_node"])[start:]
    floor=np.asarray(unit["pre_temp"])[start:]-unit["max_overcooling"]
    floor_fail=int((cool & (roomT<floor-.001)).sum())
    reverse=int((cool & (tout-tin>1e-4+2*np.spacing(np.float32(np.max(abs(tout)))))).sum())
    reheat=float(col("aircon.reheat")[start:].max(initial=0))
    surface=surface_audit(unit,mass,tin,tout,xin,cool)
    passed=(a["coil_W"]<=.1 and not(over or off or a["supersat"] or a["air_excess"] or floor_fail or reverse or reheat or surface["below_surface_floor_0p001K"])
            and all(v<=lim for v,lim in zip(a["balances"],(.01,1e-8,1e-6))))
    return {"balances":a["balances"],"coil_W":a["coil_W"],"over":over,"off_W":off,
            "supersat":a["supersat"],"air_excess":a["air_excess"],"room_floor_fail":floor_fail,
            "reverse":reverse,"reheat_W":reheat,"energy_kWh":sum(e["power_kWh"] for e in a["hvac"]["equipment"].values()),
            "cooling_h":int(cool.sum()),"heating_h":int((op[start:]==1).sum()),
            "humidity_unmet_h":int((cool & (col("aircon.room_rh")[start:]>60.1)).sum()),
            "temperature_unmet_h":a["unmet"],**surface,"passed":passed}


def synthetic_cases(name):
    house = annual.ac4 if name == "ac4" else annual.duct
    for fixed, moist in itertools.product((False, True), repeat=2):
        levels = ((60 if moist or house is annual.duct else 55),) if fixed else (50,55,60)
        for rh in levels:
            raw = annual.model(house, fixed)
            raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
            for unit in raw["aircon"]:
                unit["pre_rh"] = float(rh)
            model = build_config(raw, output_path=None)
            yield f"synthetic-{name}-{int(fixed)}-{int(moist)}-{rh}", model, "synthetic"


def series(root, schema, field, n, key):
    keys = schema[field.replace(".", "_")]["keys"]
    return np.memmap(root/(field+".f32.bin"), "<f4", "r").reshape(n,len(keys))[:,keys.index(key)].astype(float)


def audit_success(model, output, meta, kind, root, schema):
    n = model["simulation"]["index"]["length"]
    if kind == "humidity-year":
        return audit_humidity_year(model,output,root,schema)
    if kind == "synthetic":
        result = annual.check(model, output)
        return {"balances": result[:3], "coil_W": result[3], "passed": True}
    if kind != "summer":
        audit_model = model
        if kind == "auto":
            audit_model = dict(model, nodes=[
                dict(unit, mode=series(root,schema,"aircon.operating_mode",n,unit["key"]).astype(int).tolist())
                if unit["type"] == "aircon" else unit for unit in model["nodes"]])
        a = tokyo.audit(audit_model, output)
        over = sum(e[k]["above_rating_plus_1mW_h"] for e in a["hvac"]["equipment"].values()
                   for k in ("heating","cooling"))
        off = max(e["off_max_W"] for e in a["hvac"]["equipment"].values())
        passed = (a["coil_W"] <= .1 and not(over or off or a["supersat"] or a["air_excess"])
            and all(v <= lim for v,lim in zip(a["balances"],(.01,1e-8,1e-6))))
        return {"balances":a["balances"],"coil_W":a["coil_W"],"off_W":off,"over":over,
                "supersat":a["supersat"],"air_excess":a["air_excess"],
                "energy_kWh":sum(e["power_kWh"] for e in a["hvac"]["equipment"].values()),"passed":passed}
    # Same summer limits as the #1010 generation and audit.
    unit, = (u for u in model["nodes"] if u["type"]=="aircon")
    key = unit["key"]
    edge, = [e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+key)]
    inlet = edge.split("->")[0]
    col = lambda field,k=key: series(root,schema,field,n,k)
    mass = abs(col("vent.mass_flow_rate",edge))
    tin,tout = col("thermal.temperature",inlet),col("thermal.temperature")
    xin,xout = col("humidity.x",inlet),col("humidity.x")
    op = col("aircon.operating_mode")
    q = col("aircon.sensible_heat")+col("aircon.latent_heat")
    active = op==2
    if model["simulation"]["coupling"]["moist_enthalpy_enabled"]:
        coil = np.maximum(0,mass*(1006*(tin-tout)+(2500800+1846*tin)*xin-(2500800+1846*tout)*xout))
    else:
        coil = np.maximum(0,mass*1006*(tin-tout))+mass*np.maximum(0,xin-xout)*(2500800-2366.8*tout)
    coil_error = float(abs(coil-q)[active].max(initial=0))
    rating = unit["ac_spec"]["Q"]["cooling"]
    limit = 1000*next(rating[k] for k in ("max","rtd","mid") if k in rating)
    floor = int((active & (col("thermal.temperature",unit["set_node"]) < 25-.001)).sum())
    over = int((q>limit+.001).sum())
    off = float(q[op==0].max(initial=0))
    reheat = float(col("aircon.reheat").max(initial=0))
    reverse = int((active & (tout-tin > 1e-4+2*np.spacing(np.float32(np.max(abs(tout)))))).sum())
    balances = np.max([abs(b).max(axis=1) for _,b in room_audit(model,output,start=1)],axis=0).tolist()
    passed = (coil_error<=.1 and not(floor or over or off or reheat or reverse)
              and all(v<=lim for v,lim in zip(balances,(.01,1e-8,1e-6))))
    return {"balances":balances,"coil_W":coil_error,"over":over,"floor":floor,"off_W":off,
            "reheat_W":reheat,"reverse":reverse,"energy_kWh":float(col("aircon.power").sum()/1000),"passed":passed}


def run(exe, data, model, kind, mode, name, reports, save_series=None):
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    env.update(VTSIMNX_DATA_PROFILE="1", VTSIMNX_NEWTON_PROFILE="1")
    if mode != "release":
        env["VTSIMNX_PROBE_SEQUENTIAL"] = mode
    row = {"mode":mode, "binary_sha256":sha_file(exe)}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root/"in.json").write_bytes(data)
        output = root/"out.json"
        start = time.monotonic()
        try:
            p = subprocess.run([str(exe),"in.json","out.json"], cwd=root, env=env,
                stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=1800)
            row.update(returncode=p.returncode, wall_s=time.monotonic()-start)
            lines = p.stderr.decode(errors="replace").splitlines()
            print(name, Counter(l for l in lines if l.startswith("GATE ")),flush=True)
            events = [line.split("\t")[1:] for line in lines if line.startswith("SEQ_PROBE\t")]
            rejects = [line.split("\t")[1:] for line in lines if line.startswith("ACCEPTANCE_PROBE\t")]
            if rejects:
                row["final_rejections"] = dict(Counter(e[1] for e in rejects))
                (reports/f"{name}-{mode}-acceptance.tsv").write_text("\n".join("\t".join(e) for e in rejects)+"\n")
            mcp_fail = [line.split("\t")[1:] for line in lines if line.startswith("MCP_FAIL\t")]
            if mcp_fail:
                row["mcp_failures"] = len(mcp_fail)
                (reports/f"{name}-{mode}-mcp-fail.tsv").write_text("\n".join("\t".join(e) for e in mcp_fail)+"\n")
            blocks = [line.split("\t")[1:] for line in lines if line.startswith("MCP_BLOCK_RECOVERED\t")]
            row["thermal_block_recovered"] = len(blocks)
            if blocks:
                (reports/f"{name}-{mode}-block.tsv").write_text("\n".join("\t".join(e) for e in blocks)+"\n")
            row["legacy_calls"] = len(events) if mode != "release" else None
            if events:
                assert all(len(e)==9 for e in events), events[:1]
                row["first_legacy"] = events[0]
                row["legacy_reasons"] = dict(Counter("|".join(e[1:7]) for e in events))
                (reports/f"{name}-{mode}.tsv").write_text("\n".join("\t".join(e) for e in events)+"\n")
            if p.returncode == 86 and mode == "strict" and len(events)==1:
                row["status"]="blocked_legacy_entry"
                return row
            meta = json.loads(output.read_bytes()) if output.exists() else {}
            if p.returncode or meta.get("status") != "ok":
                row.update(status="solver_error", error=meta.get("error","\n".join(lines[-8:])[-2000:]))
                return row
            n = model["simulation"]["index"]["length"]
            m = meta["metrics"]
            assert m["solve_timesteps"] == n
            row["metrics"] = {k:m[k] for k in ("solve_timesteps","hvac_final","coupled_iterations",
                "outer_iterations","pressure_solve_calls","aircon_recalc_total","humidity_factorizes") if k in m}
            phases = Counter()
            for line in lines:
                if line.startswith("nxprof "):
                    for field in line.split()[1:]:
                        k, v = field.split("=")
                        phases[k] += float(v)
            assert phases["nx"]
            phases.update({t["name"]:t["duration_ms"] for t in meta["timings"] if t["name"].startswith("data_profile_")})
            row["phase_ms"] = dict(phases)
            row["loop_s"] = next(t["duration_ms"]/1000 for t in meta["timings"] if t["name"]=="runSimulationLoop")
            artifacts = root/meta["artifact_dir"]
            schema = json.loads((artifacts/"schema.json").read_bytes())["series"]
            row["series"] = {f.name:sha_file(f) for f in sorted(artifacts.glob("*.f32.bin"))}
            assert len(row["series"]) == 29, len(row["series"])
            row["audit"] = audit_success(model,output,meta,kind,artifacts,schema)
            row["status"] = "ok" if row["audit"]["passed"] else "audit_failed"
            if save_series is not None:
                save_series.mkdir()
                for path in (*artifacts.glob("*.f32.bin"), artifacts/"schema.json"):
                    shutil.copyfile(path,save_series/path.name)
        except Exception as e:
            row.update(status="probe_error",error=f"{type(e).__name__}: {e}")
        return row


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--release", type=Path, required=True)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--grade", type=int)
    p.add_argument("--transport")
    p.add_argument("--house")
    p.add_argument("--reports", type=Path, required=True)
    args = p.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True)
    cases = synthetic_cases(args.house) if args.house else tokyo_cases(args.grade,args.transport)
    results=[]
    for name,model,kind in cases:
        data=dump(model)
        row={"case":name,"kind":kind,"input_sha256":hashlib.sha256(data).hexdigest(),
             "steps":model["simulation"]["index"]["length"]}
        for mode, binary in (("release",args.release),("trace",args.probe),("strict",args.probe)):
            row[mode]=run(binary.resolve(strict=True),data,model,kind,mode,name,args.reports)
        row["trace_identical"] = (row["release"]["status"] == row["trace"]["status"] == "ok"
            and row["trace"].get("series")==row["release"].get("series")
            and row["trace"].get("metrics")==row["release"].get("metrics"))
        strict=row["strict"]
        row["strict_consistent"] = (strict["status"]=="blocked_legacy_entry" and
            strict.get("first_legacy")==row["trace"].get("first_legacy")) or (
            strict["status"]=="ok" and row["trace"].get("legacy_calls")==0
            and strict.get("series")==row["release"].get("series"))
        results.append(row)
        (args.reports/"results.json").write_text(json.dumps(results,indent=2,ensure_ascii=False))
        print("CASE",name,"trace",row["trace"]["status"],row["trace"].get("legacy_calls"),
            "strict",strict["status"],strict.get("first_legacy"),"release/trace equality",row["trace_identical"],flush=True)
    assert len(results)==(8 if args.house else 10),len(results)
    assert all(r["trace_identical"] and r["strict_consistent"] for r in results), "Unexpected failure; inspect saved reports"


if __name__ == "__main__":
    main()

