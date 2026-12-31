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
        if not name.endswith("coil_aoaf"): continue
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
            if row["baseline"]["status"]==row["candidate"]["status"]=="ok":
                try:
                    row["differences"]=compare_series(temp/"baseline",temp/"candidate")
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
    assert len(result)==1,len(result)
    assert all(r["candidate"]["status"]=="ok" for r in result), "Candidate annual physical audit failed"
    # The baseline may reproduce the already recorded HRV convergence failure.
    # A failed baseline is never described as a numerical equivalence pass.
    for r in result:
        if r["baseline"]["status"]=="ok":
            assert "differences" in r and all(not v["nonfinite_mismatch"] for v in r["differences"].values())
        else:
            assert "HRV recovery boundaries did not converge" in r["baseline"].get("error",""), r["baseline"].get("error")


if __name__=="__main__":
    main()
