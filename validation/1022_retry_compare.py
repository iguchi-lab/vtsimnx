"""Water-boundary retry experiment; compare traced builds on the same 500 h cases."""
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


def control_audit(path, model):
    schema = json.loads((path/"schema.json").read_bytes())["series"]
    n = model["simulation"]["index"]["length"]
    unit, = (u for u in model["nodes"] if u["type"] == "aircon")
    t = probe.series(path, schema, "thermal.temperature", n, unit["set_node"])
    m = probe.series(path, schema, "aircon.operating_mode", n, unit["key"])
    rh = probe.series(path, schema, "aircon.room_rh", n, unit["key"])
    required_t = np.broadcast_to(np.asarray(unit["pre_temp"], float), t.shape)
    required_rh = np.broadcast_to(np.asarray(unit["pre_rh"], float), rh.shape)
    delta = required_t - t
    cold_dry = (m == 2) & (delta > 0.1) & (rh < required_rh - 0.1)
    strong = cold_dry & (delta > 1.0)
    return dict(cooling_h=int((m == 2).sum()),
                cold_dry_h=int(cold_dry.sum()),
                strong_cold_dry_h=int(strong.sum()),
                cold_dry_Kh=float(delta[cold_dry].sum()))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--grade",type=int,required=True)
    p.add_argument("--transport",required=True)
    p.add_argument("--reports",type=Path,required=True)
    args=p.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True)
    result=[]
    for name, model, kind in probe.humidity_annual_cases(args.grade,args.transport):
        data=probe.dump(model)
        row={"case":name,"input_sha256":hashlib.sha256(data).hexdigest(),"steps":model["simulation"]["index"]["length"]}
        with tempfile.TemporaryDirectory() as tmp:
            temp=Path(tmp)
            for label, path in (("baseline",args.baseline),("candidate",args.candidate)):
                report=args.reports/label
                report.mkdir(exist_ok=True)
                row[label]=probe.run(path.resolve(strict=True),data,model,kind,"release",name,
                                     report,temp/label)
                row[label]["counts"]=reason_counts(report,name)
                if row[label]["status"] == "ok":
                    row[label]["control_audit"] = control_audit(temp/label, model)
            if row["baseline"]["status"]==row["candidate"]["status"]=="ok":
                try:
                    row["differences"]=compare_series(temp/"baseline",temp/"candidate")
                    unit,=(u for u in model["nodes"] if u["type"]=="aircon")
                    schema=json.loads((temp/"baseline"/"schema.json").read_bytes())["series"]
                    for field,key in [("thermal.temperature",unit["set_node"]),("aircon.room_rh",unit["key"])]:
                        a,b=[probe.series(temp/label,schema,field,model["simulation"]["index"]["length"],key)
                             for label in ("baseline","candidate")]
                        diff=np.abs(a-b)
                        idx=int(np.nanargmax(diff))
                        print("CONTROL",name,field,key,idx,a[idx],b[idx],diff[idx],np.nanmean(diff),flush=True)
                    print("AUDIT",name,row["baseline"]["control_audit"],row["candidate"]["control_audit"],flush=True)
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
    assert len(result)==2,len(result)
    # Product regression against the fixed release. If a release HRV failure
    # repeats exactly, label it unresolved instead of reporting a pass.
    for r in result:
        b,c=r["baseline"],r["candidate"]
        assert c["status"]=="ok" or (b["status"]==c["status"]=="solver_error" and
               "HRV recovery boundaries did not converge" in b.get("error","") and
               b.get("error")==c.get("error")), ("Candidate annual physical audit failed",r["case"],b.get("error"),c.get("error"))
    # The baseline may reproduce the already recorded HRV convergence failure.
    # A failed baseline is never described as a numerical equivalence pass.
    for r in result:
        if r["baseline"]["status"]=="ok":
            assert "differences" in r and all(not v["nonfinite_mismatch"] for v in r["differences"].values())
        else:
            assert "HRV recovery boundaries did not converge" in r["baseline"].get("error",""), r["baseline"].get("error")


if __name__=="__main__":
    main()
