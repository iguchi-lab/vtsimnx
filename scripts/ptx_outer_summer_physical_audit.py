"""Independent all-hour cold-start audit of the four fixed synthetic summer inputs."""
import copy
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from engine.tools import compare_solvers as cs
from scripts import audit_standard_rooms, audit_standard_hvac, audit_room_condensation, audit_surface_condensation
from scripts.ptx_manifest_attribution import execute, compare_field
from scripts.verify_tokyo_matrix import require_direct_ptx_steps


def series(fields, name, key):
    keys, data, _ = fields[name]
    return data[:, keys.index(key)].astype(float)


def enthalpy(fields, key):
    t = series(fields, "thermal_temperature", key)
    x = series(fields, "humidity_x", key)
    return 1006*t + (2500800 + 1846*t)*x


def audit(model, root, fields, strict):
    result = root/"output.json"
    meta = json.loads(result.read_bytes())
    n = model["simulation"]["index"]["length"]
    assert n == 400 and meta["metrics"]["solve_timesteps"] == n
    if strict:
        require_direct_ptx_steps(root/meta["artifact_dir"]/"solver.log", n)
    audit_model = copy.deepcopy(model)
    audit_model["simulation"].setdefault("warmup", {"steps": 0})
    rooms = [node["key"] for node in model["nodes"] if node.get("v",0)>0
             and all(node.get(k) for k in ("calc_p","calc_t","calc_x"))]
    assert len(rooms) == 13
    room_ledgers = list(audit_standard_rooms.audit(audit_model, result, rooms))
    assert len(room_ledgers) == len(rooms) and all(v.shape==(3,n) for _,v in room_ledgers)
    balances = np.max([np.abs(v).max(axis=1) for _,v in room_ledgers], axis=0).tolist()
    hvac = audit_standard_hvac.audit(audit_model, result)
    bulk = audit_room_condensation.audit(audit_model, result)
    audit_surface_condensation.audit(audit_model, result)
    supersat = sum(v["above_100_h"] for v in bulk["nodes"].values())
    over = sum(v[m]["above_rating_plus_1mW_h"] for v in hvac["equipment"].values()
               for m in ("heating","cooling"))
    coil, air_excess = 0., 0
    active_steps = {}
    for unit in (node for node in model["nodes"] if node.get("type")=="aircon"):
        key = unit["key"]
        edge, = (e for e in fields["vent_mass_flow_rate"][0] if e.endswith("->"+key))
        mass = series(fields,"vent_mass_flow_rate",edge)
        air = mass*np.abs(enthalpy(fields,key) - enthalpy(fields,edge.split("->")[0]))
        q = series(fields,"aircon_sensible_heat",key) + series(fields,"aircon_latent_heat",key)
        assert np.all(np.isfinite(air)) and np.all(np.isfinite(q))
        active_steps[key] = int((q>0).sum())
        coil = max(coil,float(np.abs(air-q)[q>0].max(initial=0)))
        for code, mode in enumerate(("heating","cooling"),1):
            limit = hvac["equipment"][key][mode]["rating_W"]
            air_excess += int(np.count_nonzero((np.asarray(unit["mode"]) == code) & (air>limit+.03)))
    # Identical strict inventory thresholds; no physical tolerance relaxed.
    physical = not (over or supersat or air_excess or coil>.1 or
                    any(v>t for v,t in zip(balances,(.01,1e-8,1e-6))))
    return {"physical":physical,"balances":balances,"coil_W":coil,"over":over,
            "air_excess":air_excess,"supersat":supersat,"active_steps":active_steps,
            "hvac":hvac}


def main():
    reports=[]
    for name in ("house-05","house-06","house-07","house-08"):
        source = Path("cases", name+".json")
        label = source.with_suffix(".name").read_text().strip()
        assert label.startswith("全館空調 夏400h") and ("湿りエンタルピー" in label)==(name in ("house-07","house-08"))
        model = json.loads(source.read_bytes())
        model["simulation"].setdefault("log",{})["verbosity"]=1
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            cfg = root/"case.json"
            cfg.write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
            fields = {s:execute(Path(s,"vtsimnx_solver").resolve(),cfg,root/s,[]) for s in ("base","candidate")}
            assert fields["base"].keys()==fields["candidate"].keys()
            differences = [compare_field(k,fields["base"][k],fields["candidate"][k]) for k in sorted(fields["base"])]
            assert not any(d["nonfinite_mismatch"] for d in differences)
            groups = {}
            for d in differences:
                if d["max"] is not None:
                    group = cs.group_of(d["file"].removesuffix(".f32.bin"))
                    groups[group] = max(groups.get(group,0.),d["max"]["delta"])
            result = {"case":name,"name":label,"input_sha256":hashlib.sha256(source.read_bytes()).hexdigest(),
                      "groups":groups,"differences":differences}
            for s in ("base","candidate"):
                try:
                    result[s] = audit(model,root/s,fields[s],s=="candidate")
                except Exception as exc:
                    result[s] = {"physical":False,"audit_error":f"{type(exc).__name__}: {exc}"}
            reports.append(result)
            print("SUMMER_PHYSICAL",json.dumps({k:v for k,v in result.items() if k!="differences"},ensure_ascii=False,allow_nan=False),flush=True)
            Path("summer-physical.json").write_text(json.dumps(reports,ensure_ascii=False,allow_nan=False))
    assert len(reports)==4 and all(r["candidate"]["physical"] for r in reports)


if __name__=="__main__":
    main()
