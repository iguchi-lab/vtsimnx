"""Diagnose fixed V31 operating-point differences, not a relaxation of the regression suite."""
import collections
import concurrent.futures
import json
from pathlib import Path
import tempfile

import numpy as np

from engine.tools import compare_solvers as cs
from scripts.ptx_manifest_attribution import execute, compare_field, row_identity, case_identity
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa

FIELDS = ("thermal_temperature", "humidity_x", "vent_flow_rate", "vent_mass_flow_rate",
          "aircon_operating_mode", "aircon_sensible_heat", "aircon_latent_heat",
          "aircon_power", "aircon_cop", "aircon_temperature_unmet", "aircon_humidity_unmet")
MARKERS = ("能力判定:", "DUCT_CENTRAL風量補正", "duct-fan-only", "duct-min-speed",
           "duct-capacity-recovery", "最終状態整合", "発停", "再起動", "運転状態", "PTX numerical")

def safe(v):
    if isinstance(v, dict):
        return {k:safe(x) for k,x in v.items()}
    if isinstance(v, list):
        return [safe(x) for x in v]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v

def series(fields, key, vertex):
    keys, data, _ = fields[key]
    return data[:,keys.index(vertex)].astype(np.float64)

def stats(data):
    return {"max":float(np.max(np.abs(data))), "n_nonfinite":int(np.count_nonzero(~np.isfinite(data)))}

def log_audit(log, expected, focus):
    last_ptx, final, step = "", False, 1
    bad, events = [], []
    for line in log.splitlines():
        if "[beta-coupling]" in line:
            last_ptx = line
            final = False
        if "最終状態整合" in line:
            final = True
        if step in focus and any(marker in line for marker in MARKERS):
            events.append({"step":step,"line":line.strip()})
        if "タイムステップ終了" in line:
            if not final or not all(marker in last_ptx for marker in (
                         " accepted=1 ", " direct=1 ", " controlOnly=0 ", " provisional=none ")):
                bad.append(step)
            last_ptx, final = "", False
            step += 1
    return {"steps":step-1,"expected":expected,"bad":bad,"events":events}

def audit(root, data, mode, focus, strict):
    s=lambda key, node:series(data,key,node)
    t_in,t_out=s("thermal_temperature","return"),s("thermal_temperature","AC")
    x_in,x_out=s("humidity_x","return"),s("humidity_x","AC")
    q_in=s("vent_flow_rate","return->AC")
    m_in=s("vent_mass_flow_rate","return->AC") if "vent_mass_flow_rate" in data else None
    if mode=="mass" and m_in is None:
        raise ValueError("mass-balance input without dry mass output")
    # Both modes appear in the pre-existing test matrix; use the actual
    # specified mass basis, never choose the smaller energy residual.
    flowfield="vent_mass_flow_rate" if mode=="mass" else "vent_flow_rate"
    mdot=m_in if mode=="mass" else 1.2*q_in
    q_s,q_l=s("aircon_sensible_heat","AC"),s("aircon_latent_heat","AC")
    processed=q_s+q_l
    h_in=1006*t_in+(2500800+1846*t_in)*x_in
    h_out=1006*t_out+(2500800+1846*t_out)*x_out
    heat=np.abs(mdot*(h_out-h_in))
    active=processed>0
    # Existing operating-point tests use .03 W on wet air-side heat.
    # Also record every inactive row; never use zero flow to excuse an
    # active load, and never treat an unknown check as a physical pass.
    defect=np.abs(heat-processed)
    balance=stats(s(flowfield,"return->AC")-s(flowfield,"AC->supply"))
    dry_air=stats(m_in-s("vent_mass_flow_rate","AC->supply")) if m_in is not None else None
    flow_path=stats(s(flowfield,"return->AC")-s(flowfield,"supply->room"))
    capacity=np.where(t_out>=t_in,7733.992,7664.646)
    capacity_excess=np.maximum(0.,processed-capacity)
    rh={}
    for name in ("room","return","supply","AC"):
        tx=s("thermal_temperature",name)
        xx=s("humidity_x",name)
        ratio=100*vapor_pressure_from_humidity_ratio_pa(xx)/saturation_vapor_pressure_pa(tx)
        rh[name]=float(np.max(ratio))
    meta=json.loads((root/"output.json").read_bytes())
    art=root/meta["artifact_dir"]
    profile=meta.get("metrics",{}).get("aircon_profile")
    log=log_audit((art/"solver.log").read_text(),len(q_in),focus) if strict else {}
    vals={str(i):{key:{k:float(v) for k,v in zip(data[key][0],data[key][1][i-1])}
       for key in FIELDS if key in data} for i in focus if 0<i<=len(q_in)}
    return safe({"active_steps":int(active.sum()),"coil_energy_max_W":float(defect.max()),
        "coil_energy_over_003_steps":[int(i+1) for i in np.flatnonzero(defect>.03)],
        "coil_active_max_W":float(defect[active].max(initial=0.)),
        "coil_inactive_max_W":float(defect[~active].max(initial=0.)),
        "coil_flow_balance":balance,"coil_dry_mass_balance":dry_air,"flow_path_balance":flow_path,
        "capacity_excess_W":float(capacity_excess.max()),
        "capacity_over_001_steps":[int(i+1) for i in np.flatnonzero(capacity_excess>.001)],
        "max_rh_percent":rh,"zero_flow_power_steps":[int(i+1) for i in np.flatnonzero((np.abs(q_in)<1e-5)&(s("aircon_power","AC")>0))],
        "log":log,"profile_available":bool(profile),
        "profile_omitted":profile.get("omitted",0) if profile else None,
        "profile":profile,"values":vals})

def replay(entry):
    key,row,p=entry
    flags=p.read_text().splitlines() if p.suffix==".mode" else []
    inp=p.with_name(key[0]+".json")
    report={"key":key[0],"flags":key[1],"name":row["name"]}
    try:
        raw=json.loads(inp.read_text())
        mode=raw.get("simulation",{}).get("ventilation_balance")
        if mode not in ("volume","mass"):
            # A normalized solver input may name the balance setting under
            # the simulation constants. Report the schema rather than guess.
            raise ValueError(f"unknown ventilation_balance {mode!r}; top keys={list(raw)}")
        with tempfile.TemporaryDirectory(prefix="ptx-duct-audit-") as temp:
            root=Path(temp)
            a=execute(Path("base/vtsimnx_solver").resolve(),inp,root/"base",flags)
            b=execute(Path("strict/vtsimnx_solver").resolve(),inp,root/"strict",flags)
            assert a.keys()==b.keys()
            details=[compare_field(k,a[k],b[k]) for k in sorted(a)]
            grouped={}
            focus=set()
            for d in details:
                if d["max"] is not None:
                    group=cs.group_of(d["file"].removesuffix(".f32.bin"))
                    grouped[group]=max(grouped.get(group,0.),d["max"]["delta"])
                    if d["field"] in FIELDS:
                        i=d["max"]["step"]
                        focus.update((i-1,i,i+1))
            flow_a=series(a,"vent_flow_rate","return->AC")
            flow_b=series(b,"vent_flow_rate","return->AC")
            t_a=series(a,"thermal_temperature","AC")
            t_b=series(b,"thermal_temperature","AC")
            both_off=(np.abs(flow_a)<1e-5)&(np.abs(flow_b)<1e-5)
            both_active=(series(a,"aircon_sensible_heat","AC")+series(a,"aircon_latent_heat","AC")>0)&(
               series(b,"aircon_sensible_heat","AC")+series(b,"aircon_latent_heat","AC")>0)
            room=np.abs(series(a,"thermal_temperature","room")-series(b,"thermal_temperature","room"))
            focus=sorted(i for i in focus if 0<i<=len(room))
            report.update(mode=mode,group_match=grouped==row["differences"],
              nonfinite_mismatch=sum(d["nonfinite_mismatch"] for d in details),
              differences=[d for d in details if d["max"]], room_max_K=float(room.max()),
              outlet_max_K=float(np.max(np.abs(t_b-t_a))),
              outlet_both_no_flow_max_K=float(np.max(np.abs(t_b[both_off]-t_a[both_off]),initial=0.)),
              outlet_both_loaded_max_K=float(np.max(np.abs(t_b[both_active]-t_a[both_active]),initial=0.)),
              control_base=audit(root/"base",a,mode,focus,False),
              control_ptx=audit(root/"strict",b,mode,focus,True))
    except Exception as exc:
        report["error"]=f"{type(exc).__name__}: {exc}"
    return report

def main():
    rows=[json.loads(l) for l in Path("inventory/results.jsonl").read_text().splitlines()]
    assert len(rows)==2365
    selected=[r for r in rows if r["base"] and r["ok"] and r["changed"] and
              r["name"].startswith("tests_py/test_duct_operating_point.py::")]
    assert len(selected)==98
    index={row_identity(r):r for r in selected}
    assert len(index)==len(selected)
    paths=sorted(Path("cases").glob("*.json"))+sorted(Path("cases").glob("*.mode"))
    found={case_identity(p):p for p in paths}
    assert len(found)==len(paths)
    missing=set(index)-set(found)
    print("DUCT_POINT_SELECTION",json.dumps({"selected":len(selected),"missing":sorted(missing)},ensure_ascii=False),flush=True)
    assert not missing
    results=[]
    with concurrent.futures.ThreadPoolExecutor(4) as pool, Path("duct-point-attribution.jsonl").open("w") as f:
        for r in pool.map(replay,[(k,index[k],found[k]) for k in sorted(index)]):
            results.append(r)
            f.write(json.dumps(safe(r),ensure_ascii=False,allow_nan=False)+"\n")
            pt=r.get("control_ptx",{})
            summary={k:r.get(k) for k in ("key","flags","name","mode","group_match","nonfinite_mismatch","room_max_K","outlet_max_K","outlet_both_no_flow_max_K","outlet_both_loaded_max_K","error")}
            summary["physical"]={k:pt.get(k) for k in ("coil_energy_max_W","coil_active_max_W","coil_inactive_max_W","coil_flow_balance","capacity_excess_W","max_rh_percent","profile_available","profile_omitted")}
            summary["log"]={k:pt.get("log",{}).get(k) for k in ("steps","expected","bad")}
            print("DUCT_POINT_DIAG",json.dumps(safe(summary),ensure_ascii=False,allow_nan=False),flush=True)
    good=[r for r in results if "error" not in r]
    counts={"total":len(results),"replay_error":len(results)-len(good),
            "group_match":sum(r["group_match"] for r in good),
            "nonfinite_mismatch":sum(r["nonfinite_mismatch"] for r in good),
            "coil_003_exceeded":sum(bool(r["control_ptx"]["coil_energy_over_003_steps"]) for r in good),
            "capacity_001_exceeded":sum(bool(r["control_ptx"]["capacity_over_001_steps"]) for r in good),
            "log_rejection":sum(r["control_ptx"]["log"]["steps"]!=r["control_ptx"]["log"]["expected"] or bool(r["control_ptx"]["log"]["bad"]) for r in good),
            "profile_missing_or_omitted":sum(not r["control_ptx"]["profile_available"] or r["control_ptx"]["profile_omitted"]!=0 for r in good)}
    print("DUCT_POINT_DIAG_COUNTS",json.dumps(counts),flush=True)
    assert len(results)==98 and counts["group_match"]==98 and counts["nonfinite_mismatch"]==0
    assert counts["replay_error"]==0 and counts["profile_missing_or_omitted"]==0
    # Any unexpected physics is visible in the artifact and summary; the
    # diagnostic is not a blanket physical acceptance or the merge gate.

if __name__=="__main__":
    main()
