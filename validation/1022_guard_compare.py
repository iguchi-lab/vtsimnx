"""Compare the fixed-fan duct guard control-only hand-off; never alter acceptance."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import tempfile

import numpy as np

probe = importlib.import_module("validation.1022_probe")
comparison = importlib.import_module("validation.1022_standard_compare")


def operating_summary(path, model):
    schema = json.loads((path/"schema.json").read_bytes())["series"]
    n = model["simulation"]["index"]["length"]
    unit, = (u for u in model["nodes"] if u["type"] == "aircon")
    t = probe.series(path, schema, "thermal.temperature", n, unit["key"])
    mode = probe.series(path, schema, "aircon.operating_mode", n, unit["key"])
    cool, heat = mode == 2, mode == 1
    t_in = probe.series(path,schema,"thermal.temperature",n,unit["in_node"])
    edge, = (e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->"+unit["key"]))
    mass = probe.series(path,schema,"vent.mass_flow_rate",n,edge)
    q_reverse = np.maximum(0., mass * 1006. * (t-t_in))
    return dict(cooling_min_C=float(t[cool].min(initial=120)),
                heating_max_C=float(t[heat].max(initial=-80)),
                cooling_below5_h=int((cool & (t<5.)).sum()),
                heating_above60_h=int((heat & (t>60.)).sum()),
                reverse_cooling_h=int((cool & (t>t_in+1e-4) & (mass>1e-8)).sum()),
                reverse_cooling_max_W=float(q_reverse[cool].max(initial=0)),
                reverse_cooling_kWh=float(q_reverse[cool].sum()/1000),
                reverse_heating_h=int((heat & (t<t_in-1e-4) & (mass>1e-8)).sum()),
                reverse_heating_max_W=float(np.maximum(0.,mass*1006.*(t_in-t))[heat].max(initial=0)),
                fan_only_h=int(((mode==0) & (mass>1e-8)).sum()))


def controlled_room_diff(base, candidate, model):
    schema = json.loads((base/"schema.json").read_bytes())["series"]
    n = model["simulation"]["index"]["length"]
    rooms = [v["key"] for v in model["nodes"] if v.get("type")=="normal"
             and v.get("calc_t") and v.get("v",0)>0]
    delta = {}
    for k in rooms:
        a = probe.series(base,schema,"thermal.temperature",n,k)
        b = probe.series(candidate,schema,"thermal.temperature",n,k)
        delta[k] = float(np.abs(a-b).max(initial=0))
    return delta


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--baseline",type=Path,required=True)
    p.add_argument("--candidate",type=Path,required=True)
    p.add_argument("--grade",type=int,required=True)
    p.add_argument("--reports",type=Path,required=True)
    args=p.parse_args()
    args.reports.mkdir(parents=True,exist_ok=True)
    name,model,kind=next((n,m,k) for n,m,k in probe.tokyo_cases(args.grade,"enthalpy")
                         if n.startswith("auto-") and n.endswith("-05p-std"))
    data=probe.dump(model)
    row=dict(case=name,input_sha256=hashlib.sha256(data).hexdigest(),
             steps=model["simulation"]["index"]["length"])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        for label,executable in (("baseline",args.baseline),("candidate",args.candidate)):
            report=args.reports/label
            report.mkdir(exist_ok=True)
            r=probe.run(executable.resolve(strict=True),data,model,kind,"trace",name,report,root/label)
            row[label]=r
            if r["status"]=="ok":
                row[label]["operating_summary"]=operating_summary(root/label,model)
        if row["baseline"]["status"]==row["candidate"]["status"]=="ok":
            row["differences"]=comparison.compare_series(root/"baseline",root/"candidate")
            row["room_T_max_abs"]=controlled_room_diff(root/"baseline",root/"candidate",model)
    (args.reports/"comparison.json").write_text(json.dumps(row,ensure_ascii=False,indent=2))
    assert row["baseline"]["status"]==row["candidate"]["status"]=="ok", row
    assert all(not v["nonfinite_mismatch"] for v in row["differences"].values())
    b,c=row["baseline"],row["candidate"]
    assert c["operating_summary"]["cooling_below5_h"]<=b["operating_summary"]["cooling_below5_h"]
    assert c["operating_summary"]["heating_above60_h"]<=b["operating_summary"]["heating_above60_h"]
    assert c["operating_summary"]["reverse_heating_h"]==0
    assert c["operating_summary"]["reverse_cooling_h"]==0
    print(name,b["legacy_calls"],c["legacy_calls"],"control max T difference",max(row["room_T_max_abs"].values()),
          "mode changes",row["differences"]["aircon.operating_mode.f32.bin"]["changed"],flush=True)


if __name__=="__main__":
    main()
