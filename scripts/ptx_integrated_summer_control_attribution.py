"""Attribute the remaining material-initial wet summer difference, fixed solver SHAs."""
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from scripts.ptx_manifest_attribution import execute, compare_field
from scripts.ptx_outer_summer_physical_audit import audit, series

ROLES = ("base", "provisional", "candidate")


def clean(value):
    if isinstance(value, dict):
        return {k: clean(v) for k, v in value.items()}
    if isinstance(value, list):
        return [clean(v) for v in value]
    if isinstance(value, float) and not np.isfinite(value):
        return None
    return value


def profile(root, steps):
    meta = json.loads((root/"output.json").read_bytes())
    p = meta["metrics"]["aircon_profile"]
    assert p["omitted"] == 0
    selected = []
    for raw in p["rows"]:
        row = dict(zip(p["columns"], raw))
        if row["step_1based"] in steps:
            row["units"] = [dict(zip(p["unit_columns"], u)) for u in row["units"]]
            selected.append(row)
    return selected


def main():
    source = Path("cases/house-08.json")
    model = json.loads(source.read_bytes())
    model["simulation"].setdefault("log", {})["verbosity"] = 1
    unit, = [n for n in model["nodes"] if n.get("type") == "aircon"]
    key=unit["key"]
    rooms=sorted(n["key"] for n in model["nodes"] if n.get("v",0)>0
                 and all(n.get(f) for f in ("calc_p","calc_t","calc_x")))
    assert len(rooms)==13
    report={"case":"house-08","input_sha256":hashlib.sha256(source.read_bytes()).hexdigest()}
    assert report["input_sha256"] == "ffeb489ce576eba1ea4166857e247cd9969d58fccbd58ddbf5424d6f3f9e15b6"
    with tempfile.TemporaryDirectory() as temp:
        root=Path(temp)
        path=root/"case.json"
        path.write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
        data={r:execute(Path(r,"vtsimnx_solver").resolve(),path,root/r,[]) for r in ROLES}
        assert all(data[r].keys()==data["base"].keys() for r in ROLES)
        ledgers={r:audit(model,root/r,data[r],r!="base") for r in ROLES}
        report["physical"]=ledgers
        totals={r:series(data[r],"aircon_sensible_heat",key)+series(data[r],"aircon_latent_heat",key) for r in ROLES}
        steps=set()
        differences={}
        for r in ROLES[1:]:
            mismatched=np.flatnonzero((totals[r]>0)!=(totals["base"]>0))+1
            peaks={room:float(np.max(np.abs(series(data[r],"thermal_temperature",room)-
                                         series(data["base"],"thermal_temperature",room)))) for room in rooms}
            d=[compare_field(f,data["base"][f],data[r][f]) for f in sorted(data[r])]
            assert not any(f["nonfinite_mismatch"] for f in d)
            peaks_field={f["field"]:f["max"] for f in d if f["max"] is not None}
            steps.update(map(int,mismatched))
            for f in ("thermal_temperature","aircon_sensible_heat","aircon_latent_heat","aircon_power","vent_flow_rate"):
                if f in peaks_field:
                    steps.add(int(peaks_field[f]["step"]))
            differences[r]={"on_off_disagreement_steps":mismatched.tolist(),"room_peaks_K":peaks,
                            "field_peaks":peaks_field,"active_steps":int((totals[r]>0).sum())}
        report["differences"]=differences
        steps={i+j for i in steps for j in (-1,0,1) if 0<i+j<=400}
        report["steps"]=sorted(steps)
        edge, = [e for e in data["base"]["vent_flow_rate"][0] if e.endswith("->"+key)]
        inlet=edge.split("->")[0]
        values={}
        for r in ROLES:
            f=data[r]
            samples={}
            for i in sorted(steps):
                samples[str(i)]={"sensible_W":float(series(f,"aircon_sensible_heat",key)[i-1]),
                    "latent_W":float(series(f,"aircon_latent_heat",key)[i-1]),
                    "power_W":float(series(f,"aircon_power",key)[i-1]),
                    "flow_m3s":float(series(f,"vent_flow_rate",edge)[i-1]),
                    "mass_kgs":float(series(f,"vent_mass_flow_rate",edge)[i-1]),
                    "inlet_T":float(series(f,"thermal_temperature",inlet)[i-1]),
                    "outlet_T":float(series(f,"thermal_temperature",key)[i-1]),
                    "room_T":float(series(f,"thermal_temperature",unit["set_node"])[i-1]),
                    "inlet_X":float(series(f,"humidity_x",inlet)[i-1]),
                    "outlet_X":float(series(f,"humidity_x",key)[i-1])}
            values[r]={"selected":samples,"control_trials":profile(root/r,steps)}
        report["values"]=values
        Path("summer-control-attribution.json").write_text(json.dumps(clean(report),ensure_ascii=False,allow_nan=False))
        print("SUMMER_CONTROL_ATTRIBUTION",json.dumps(clean({k:v for k,v in report.items() if k not in ("values",)}),ensure_ascii=False,allow_nan=False),flush=True)
        assert all(r["physical"] for r in ledgers.values())


if __name__=="__main__":
    main()
