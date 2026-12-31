"""Compare release and isolated production candidate on identical Tokyo inputs."""
import argparse
from collections import Counter
import hashlib
import importlib
import json
from pathlib import Path
import tempfile

import numpy as np

probe = importlib.import_module("validation.1022_probe")


def compare_series(base, candidate):
    assert json.loads((base/"schema.json").read_bytes()) == json.loads((candidate/"schema.json").read_bytes())
    diff = {}
    baseline_files = sorted(base.glob("*.f32.bin"))
    assert {f.name for f in baseline_files} == {f.name for f in candidate.glob("*.f32.bin")}
    for f in baseline_files:
        other = candidate/f.name
        assert f.stat().st_size == other.stat().st_size
        assert f.stat().st_size % 4 == 0
        # Disabled result groups still have a zero-length artifact.
        if f.stat().st_size == 0:
            diff[f.name] = dict(changed=0, nonfinite_mismatch=0, max_abs=0., sum_abs=0., count=0)
            continue
        a = np.memmap(f, "<f4", "r")
        b = np.memmap(other, "<f4", "r")
        assert a.shape == b.shape
        changed = nonfinite = 0
        maximum = total = 0.
        for start in range(0, len(a), 250000):
            x = a[start:start+250000].astype(float)
            y = b[start:start+250000].astype(float)
            good = np.isfinite(x) & np.isfinite(y)
            bad = ~good & ~((np.isnan(x)&np.isnan(y)) | (x==y))
            nonfinite += int(bad.sum())
            d = abs(x[good]-y[good])
            maximum = max(maximum, float(d.max(initial=0)))
            changed += int(np.count_nonzero(d))
            total += float(d.sum())
        diff[f.name] = dict(changed=changed, nonfinite_mismatch=nonfinite,
                            max_abs=maximum, sum_abs=total, count=len(a))
    assert len(diff)==29
    return diff


def reason_counts(report, name):
    path = report/f"{name}-trace.tsv"
    counts = Counter()
    if path.exists():
        for line in path.read_text().splitlines():
            e = line.split("\t")
            assert len(e)==9
            counts["attempted" if e[4]=="attempted" else "not_attempted"] += 1
            counts[f"{e[3]}:{e[5]}"] += 1
    return dict(counts)


def audit_direction(path, model):
    schema = json.loads((path/"schema.json").read_bytes())["series"]
    n = model["simulation"]["index"]["length"]
    equipment = {}
    for unit in (u for u in model["nodes"] if u["type"] == "aircon"):
        key, inlet = unit["key"], unit["in_node"]
        temperature = probe.series(path,schema,"thermal.temperature",n,key)
        tin = probe.series(path,schema,"thermal.temperature",n,inlet)
        mode = probe.series(path,schema,"aircon.operating_mode",n,key)
        def edge_mass(a,b):
            edge = f"{a}->{b}"
            return probe.series(path,schema,"vent.mass_flow_rate",n,edge) if edge in schema["vent_mass_flow_rate"]["keys"] else np.zeros(n)
        mass = edge_mass(inlet,key)-edge_mass(key,inlet)
        cooling = (mode==2) & (mass>1e-8)
        heating = (mode==1) & (mass>1e-8)
        q = mass*1006.*(temperature-tin)
        equipment[key] = dict(
            reverse_cooling_h=int((cooling & (temperature>tin+1e-4)).sum()),
            reverse_heating_h=int((heating & (temperature<tin-1e-4)).sum()),
            reverse_cooling_max_W=float(q[cooling].max(initial=0)),
            reverse_heating_max_W=float((-q[heating]).max(initial=0)),
            cooling_min_C=float(temperature[cooling].min(initial=120)),
            heating_max_C=float(temperature[heating].max(initial=-80)),
            hours_on=int((mode!=0).sum()),
            fan_only_h=int(((mode==0)&(mass>1e-8)).sum()))
    return equipment


def room_difference(base, candidate, model):
    schema=json.loads((base/"schema.json").read_bytes())["series"]
    n=model["simulation"]["index"]["length"]
    out={}
    for node in model["nodes"]:
        if node.get("type")!="normal" or not node.get("calc_t") or node.get("v",0)<=0: continue
        key=node["key"]
        a=probe.series(base,schema,"thermal.temperature",n,key)
        b=probe.series(candidate,schema,"thermal.temperature",n,key)
        d=b-a
        out[key]=dict(max_abs_K=float(np.abs(d).max(initial=0)),mean_delta_K=float(d.mean()),
                      hours_over_0p1K=int((np.abs(d)>0.1).sum()))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--grade",type=int,required=True)
    p.add_argument("--transport",required=True)
    p.add_argument("--reports",type=Path,required=True)
    p.add_argument("--annual",action="store_true")
    p.add_argument("--case")
    args=p.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True)
    result=[]
    for name, model, kind in probe.tokyo_cases(args.grade,args.transport):
        if (kind=="summer")==args.annual or (args.case and name!=args.case):
            continue
        data=probe.dump(model)
        row={"case":name,"input_sha256":hashlib.sha256(data).hexdigest(),"steps":model["simulation"]["index"]["length"]}
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)
            for label, path in (("baseline",args.baseline),("candidate",args.candidate)):
                report=args.reports/label
                report.mkdir(exist_ok=True)
                row[label]=probe.run(path.resolve(strict=True),data,model,kind,"trace",name,
                                     report,temp/label)
                row[label]["counts"]=reason_counts(report,name)
                if row[label]["status"]=="ok":
                    row[label]["direction"]=audit_direction(temp/label,model)
            # Hard-stop at the first legacy entry in the same candidate binary.
            # Finishing in PTX alone does not establish that legacy was unused.
            strict_dir=args.reports/"strict"
            strict_dir.mkdir(exist_ok=True)
            row["strict"]=probe.run(args.candidate.resolve(strict=True),data,model,kind,"strict",name,strict_dir)
            trace=row["candidate"]
            strict=row["strict"]
            row["strict_consistent"]=(strict["status"]=="ok" and trace["legacy_calls"]==0
                and strict.get("series")==trace.get("series")) or (
                strict["status"]=="blocked_legacy_entry" and trace["legacy_calls"]>0
                and strict.get("first_legacy")==trace.get("first_legacy"))
            if row["baseline"]["status"]==row["candidate"]["status"]=="ok":
                try:
                    row["differences"]=compare_series(temp/"baseline",temp/"candidate")
                    row["room_difference"]=room_difference(temp/"baseline",temp/"candidate",model)
                    row["exact_series"]=all(v["changed"]==0 for v in row["differences"].values())
                except (AssertionError, ValueError, OSError) as exc:
                    row["comparison_error"]=f"{type(exc).__name__}: {exc}"
        result.append(row)
        (args.reports/"comparison.json").write_text(json.dumps(result,indent=2,ensure_ascii=False))
        print("CASE",name,"status",row["baseline"]["status"],row["candidate"]["status"],
              "legacy",row["baseline"].get("legacy_calls"),row["candidate"].get("legacy_calls"),
              "loop_s",row["baseline"].get("loop_s"),row["candidate"].get("loop_s"),
              "max T/x",*[row.get("differences",{}).get(f,{}).get("max_abs")
                          for f in ("thermal.temperature.f32.bin","humidity.x.f32.bin")],
              "operating mode changes",row.get("differences",{}).get("aircon.operating_mode.f32.bin",{}).get("changed"),
              flush=True)
    assert len(result)==(1 if args.case else (8 if args.annual else 2)),len(result)
    assert all(r["baseline"]["status"]==r["candidate"]["status"]=="ok"
               and "differences" in r
               and all(not v["nonfinite_mismatch"] for v in r["differences"].values())
               for r in result), "Physical audit or finite-series comparison failed"


    assert all(r["strict_consistent"] for r in result), "Trace/strict inconsistency"
    # Physical bug-fixes intentionally change some operating states. Record
    # exact equality for each case and separately gate the direction audit.
    for row in result:
        for key, old in row["baseline"]["direction"].items():
            new=row["candidate"]["direction"][key]
            for mode in ("cooling","heating"):
                assert new[f"reverse_{mode}_h"]<=old[f"reverse_{mode}_h"], (row["case"],key,mode,old,new)
            if row["case"].startswith("auto-") and "-enthalpy-05p-std" in row["case"]:
                assert new["reverse_cooling_h"]==new["reverse_heating_h"]==0, (row["case"],key,new)


if __name__=="__main__":
    main()
