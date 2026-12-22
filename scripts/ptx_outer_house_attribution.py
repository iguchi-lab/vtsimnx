"""Isolated 400h summer control attribution; no solver source changes."""
import json
from pathlib import Path
import tempfile

import numpy as np
from engine.tools import compare_solvers as cs
from scripts.ptx_manifest_attribution import execute, compare_field
from scripts.verify_tokyo_matrix import require_direct_ptx_steps

EXPECTED = {
  "house-05": {
    "parent": {
      "その他": 0.000469207763671875,
      "熱量・電力 [W]": 0.078033447265625,
      "温度 [K]": 0.0012454986572265625,
      "風量 [m³/s]": 0.000005714595317840576
    },
    "first": {
      "その他": 2,
      "熱量・電力 [W]": 249.93763732910156,
      "温度 [K]": 4.467691421508789,
      "風量 [m³/s]": 0.048391662538051605
    }
  },
  "house-06": {
    "parent": {
      "その他": 0.000469207763671875,
      "熱量・電力 [W]": 0.078033447265625,
      "温度 [K]": 0.0012454986572265625,
      "風量 [m³/s]": 0.000005714595317840576
    },
    "first": {
      "その他": 2,
      "熱量・電力 [W]": 249.9287109375,
      "温度 [K]": 4.467691421508789,
      "風量 [m³/s]": 0.048391662538051605
    }
  }
}
SOLVERS = ("base", "parent", "first")
FIELDS = (
    "thermal_temperature", "humidity_x", "vent_flow_rate", "vent_mass_flow_rate",
    "aircon_sensible_heat", "aircon_latent_heat", "aircon_power", "aircon_cop",
    "aircon_temperature_unmet", "aircon_operating_mode",
)
SCREEN = {"thermal_temperature": .1, "aircon_sensible_heat": 5., "vent_flow_rate": .002}
MARKS = ("[beta-coupling]", "最終状態整合", "duct-min-speed", "風量補正", "最大処理熱量=", "Qreq=", "PTX numerical", "onoff_hold")


def compare(a, b):
    assert a.keys() == b.keys(), sorted(a.keys() ^ b.keys())
    d = [compare_field(k,a[k],b[k]) for k in sorted(a)]
    assert all(not f["nonfinite_mismatch"] for f in d)
    groups = {}
    for f in d:
        if f["max"] is not None:
            group = cs.group_of(f["file"].removesuffix(".f32.bin"))
            groups[group] = max(groups.get(group,0.), f["max"]["delta"])
    return groups, d


def point(data, field, key):
    keys, a, _ = data[field]
    return a[:,keys.index(key)].astype(float)


def clean(o):
    if isinstance(o,dict): return {k:clean(v) for k,v in o.items()}
    if isinstance(o,list): return [clean(v) for v in o]
    if isinstance(o,float) and not np.isfinite(o): return None
    return o


def select_steps(parent, first, delta):
    steps = set()
    for field, threshold in SCREEN.items():
        keys,a,_ = parent[field]
        bk,b,_ = first[field]
        b = b[:,[bk.index(k) for k in keys]]
        much = np.where(np.any(np.abs(a.astype(float)-b.astype(float))>threshold,axis=1))[0]
        if len(much):
            steps.update((int(much[0]),int(much[0])+1,int(much[0])+2))
    for d in delta:
        if d["field"] in FIELDS and d["max"]:
            i=d["max"]["step"]
            steps.update((i-1,i,i+1))
    length=len(next(iter(parent.values()))[1])
    return sorted(i for i in steps if 0<i<=length)


def details(root, fields, model, steps, direct):
    meta=json.loads((root/"output.json").read_bytes())
    art=root/meta["artifact_dir"]
    if direct:
        require_direct_ptx_steps(art/"solver.log",meta["metrics"]["solve_timesteps"])
    prof=meta["metrics"]["aircon_profile"]
    assert prof["omitted"]==0
    trials=[]
    for raw in prof["rows"]:
        row=dict(zip(prof["columns"],raw))
        if row["step_1based"] in steps:
            row["units"]=[dict(zip(prof["unit_columns"],u)) for u in row["units"]]
            trials.append(row)
    log_step=1
    events=[]
    with (art/"solver.log").open() as lines:
        for line in lines:
            if log_step in steps and any(m in line for m in MARKS):
                events.append([log_step,line.strip()])
            if "タイムステップ終了" in line:
                log_step+=1
    coils=[]
    sim=model["simulation"]
    kind=sim.get("ventilation_balance","volume")
    for unit in (n for n in model["nodes"] if n.get("type")=="aircon"):
        key=unit["key"]
        edges=[e for e in fields["vent_flow_rate"][0] if e.endswith("->"+key)]
        assert len(edges)==1,(key,edges)
        edge=edges[0]
        inlet=edge.split("->")[0]
        def h(node):
            t=point(fields,"thermal_temperature",node)
            x=point(fields,"humidity_x",node)
            return 1006*t+(2500800+1846*t)*x
        mass=(point(fields,"vent_mass_flow_rate",edge) if kind=="mass"
              else 1.2*point(fields,"vent_flow_rate",edge))
        q=point(fields,"aircon_sensible_heat",key)+point(fields,"aircon_latent_heat",key)
        air=mass*np.abs(h(inlet)-h(key))
        active=q>0
        coils.append({"key":key,"active_steps":int(active.sum()),
                      "max_air_side_heat_defect_W":float(np.abs(air-q)[active].max(initial=0)),
                      "sensible_kWh":float(point(fields,"aircon_sensible_heat",key).sum()/1000),
                      "latent_kWh":float(point(fields,"aircon_latent_heat",key).sum()/1000),
                      "power_kWh":float(point(fields,"aircon_power",key).sum()/1000)})
    values={}
    for i in steps:
        values[str(i)]={f:dict(zip(fields[f][0],map(float,fields[f][1][i-1]))) for f in FIELDS if f in fields}
    return clean({"coils":coils,"profile_rows":len(prof["rows"]),"trials":trials,"events":events,"values":values})


def main():
    reports=[]
    for name in EXPECTED:
        source=Path("cases",name+".json")
        model=json.loads(source.read_bytes())
        model["simulation"].setdefault("log",{})["verbosity"]=1
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            cfg=root/"case.json"
            cfg.write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
            data={s:execute(Path(s,"vtsimnx_solver").resolve(),cfg,root/s,[]) for s in SOLVERS}
            g1,d1=compare(data["base"],data["parent"])
            g2,d2=compare(data["base"],data["first"])
            _,delta=compare(data["parent"],data["first"])
            steps=select_steps(data["parent"],data["first"],delta)
            roomkeys={n["key"] for n in model["nodes"] if n.get("v",0)>0 and all(n.get(k) for k in ("calc_p","calc_t","calc_x"))}
            room_peaks={key:float(np.max(np.abs(point(data["parent"],"thermal_temperature",key)-point(data["first"],"thermal_temperature",key)))) for key in sorted(roomkeys)}
            control={s:details(root/s,data[s],model,steps,s!="base") for s in SOLVERS}
            report={"case":name,"exact_groups_parent":g1==EXPECTED[name]["parent"],
                    "exact_groups_first":g2==EXPECTED[name]["first"],"parent_vs_base":g1,"first_vs_base":g2,
                    "peak_room_temperature_difference_K":room_peaks,
                    "delta":delta,"steps":steps,"control":control}
            reports.append(report)
            print("HOUSE_CONTROL_DIAG",json.dumps(clean({k:report[k] for k in (
                "case","exact_groups_parent","exact_groups_first","parent_vs_base","first_vs_base",
                "peak_room_temperature_difference_K","steps")}|{"maxima":{d["field"]:d["max"] for d in delta if d["field"] in FIELDS},
                "coil":{s:control[s]["coils"] for s in SOLVERS}}),ensure_ascii=False,allow_nan=False),flush=True)
            Path("outer-house-attribution.json").write_text(json.dumps(clean(reports),ensure_ascii=False,allow_nan=False))
    assert len(reports)==2 and all(r["exact_groups_parent"] and r["exact_groups_first"] for r in reports)

if __name__=="__main__":
    main()
