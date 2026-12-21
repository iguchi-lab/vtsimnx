"""Annual manufactured passive wall-network comparison for #416 (not Tokyo).
Compare sequential and two versions of exact X+dry-wall elimination on one runner.
Parallel four-layer wall chains distribute a fixed overall thermal mass and
conductance over increasingly many nodes; reconstruct every layer balance.
"""
import argparse
from datetime import datetime, timedelta
import itertools
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np

CP, CPV, LV, RHO, DT, V, C = 1006., 1846., 2500800., 1.2, 3600., 50., 1e6
ROOMS = ("A", "B")
EDGES = (("L", "A"), ("A", "B"), ("B", "R"))
N = 8760
MODES = ("sequential", "ptx_before", "ptx_after")


def wall_panels(count):
    assert count % 4 == 0 and count >= 4
    panels=count//4
    for i in range(panels):
        yield ("A" if i%2==0 else "B"), ("R" if i%2==0 else "L"), [f"W{i}_{k}" for k in range(4)]


def model(balance, count, n=N):
    from app.builder import build_config
    hours = np.arange(n, dtype=float)
    daily = np.sin(2*np.pi*hours/24)
    annual = np.sin(2*np.pi*(hours-2400)/8760)
    pressure = np.where(hours.astype(int)//12 % 2 == 0, 6., -6.)
    gen = np.where(hours.astype(int)%24 < 12, 1e-5, 2e-6)
    dry_storage=buffer=True
    raw = {
        "simulation": {
            "index": {"start": "2025-01-01T00:00:00",
                      "end": (datetime(2025,1,1)+timedelta(hours=n-1)).isoformat(),
                      "timestep": int(DT), "length": n},
            "calc_flag": {"p":True,"t":True,"x":True,"c":False},
            "ventilation_balance": balance,
            "tolerance": {"ventilation":1e-6,"thermal":1e-6,"convergence":1e-6},
            "coupling": {"moist_enthalpy_enabled":True,"moisture_enabled":True},
        },
        "nodes": [
            {"key":"L","p":pressure.tolist(),"t":(20+3*annual+daily).tolist(),
             "x":(.007+.001*annual+.0002*daily).tolist()},
            {"key":"R","p":0.,"t":(22+3*annual-.5*daily).tolist(),
             "x":(.008+.001*annual-.0003*daily).tolist()},
            *[{"key":k,"p":0.,"t":20.,"x":.008,"v":V,
               "calc_p":True,"calc_t":True,"calc_x":True,
               **({"thermal_mass":C} if dry_storage else {})} for k in ROOMS],
        ],
        "ventilation_branches": [
            {"key":f"{a}->{b}","type":"simple_opening","alpha":.65,
             "area":.025 if i!=1 else .04, "h_from":.5+i*.5,"h_to":.5+i*.5,
             **({"humidity_generation":gen.tolist(),"humidity_source_type":"vapor_injection"} if i==0 else {})}
            for i,(a,b) in enumerate(EDGES)
        ],
        "thermal_branches":[{"key":"A->B","type":"conductance","conductance":10.}],
    }
    if buffer:
        raw["nodes"][2].update(moisture_capacity=18.,moisture_capacity_unit="kg/(kg/kg)")
    # Same total wall capacitance/conductance for every discretization.
    panels=count//4
    for room,outside,walls in wall_panels(count):
        raw["nodes"] += [
            {"key":w,"type":"layer","t":20.,"x":0.,"calc_t":True,"calc_x":False,
             "thermal_mass":4e6/count} for w in walls
        ]
        chain=[room,*walls,outside]
        for i,(a,b) in enumerate(zip(chain,chain[1:])):
            g=40./panels if i==0 else 20./panels if i==4 else 100./panels
            raw["thermal_branches"].append({"key":f"{a}->{b}","type":"conductance",
                "subtype":"convection" if i in (0,4) else "conduction","conductance":g})
    m=build_config(raw,output_path=None,add_capacity=dry_storage,add_aircon=False,
                   add_surface=False,add_moisture_capacity=buffer)
    if buffer:
        mat,=[v for v in m["nodes"] if v.get("subtype")=="moisture"]
        mat["x"]=.010
    return m,gen


def read_series(root, meta, name):
    schema=json.loads((root/"schema.json").read_bytes())
    keys=schema["series"][name]["keys"]
    raw=np.fromfile(root/meta["result_files"][name], dtype="<f4").astype(float)
    data=raw.reshape(-1,len(keys))
    assert np.isfinite(data).all(), name
    return dict(zip(keys,data.T))


def audit(root, meta, balance, count, gen, n, model):
    dry_storage=buffer=True
    t=read_series(root,meta,"thermal_temperature")
    x=read_series(root,meta,"humidity_x")
    p=read_series(root,meta,"vent_pressure")
    flow=read_series(root,meta,"vent_mass_flow_rate" if balance=="mass" else "vent_flow_rate")
    for node in model["nodes"]:
        if node["key"] in ("L", "R"):
            t[node["key"]] = np.broadcast_to(node["t"], (n,))
            x[node["key"]] = np.broadcast_to(node["x"], (n,))
    assert all(len(t[k])==n for k in ROOMS)
    layer=read_series(root,meta,"thermal_temperature_layer")
    assert len(layer)==count,len(layer)
    panels=count//4
    room_heat={room:np.zeros(n) for room in ROOMS}
    max_wall=0.
    for room,outside,walls in wall_panels(count):
        room_heat[room] += (40./panels)*(t[room]-layer[walls[0]])
        chain=[t[room],*[layer[k] for k in walls],t[outside]]
        for j,v in enumerate(chain[1:-1]):
            gl=(40. if j==0 else 100.)/panels
            gr=(20. if j==3 else 100.)/panels
            residual=(4e6/count)/DT*(v-np.r_[20.,v[:-1]])+gl*(v-chain[j])+gr*(v-chain[j+2])
            max_wall=max(max_wall,float(np.max(np.abs(residual))))
    assert max_wall<.02,max_wall
    m={k:v*(1 if balance=="mass" else RHO) for k,v in flow.items()}
    h=lambda k: CP*t[k] + (LV+CPV*t[k])*x[k]
    prev=lambda a,initial: np.r_[initial,a[:-1]]
    rh=[]; maxbalance=np.zeros(3)
    assert not meta.get("metrics",{}).get("room_condensation"), "unexpected room condensation"
    assert not meta.get("metrics",{}).get("surface_condensation"), "unexpected wall condensation"
    for room,other in (("A","B"),("B","A")):
        air=np.zeros(n)
        water=RHO*V/DT*(x[room]-prev(x[room],.008))
        vap=x[room]*(LV+CPV*t[room])
        heat=RHO*V/DT*(vap-prev(vap,.008*(LV+CPV*20))) + 10*(t[room]-t[other])+room_heat[room]
        if dry_storage:
            heat+=C/DT*(t[room]-prev(t[room],20.))
        if room=="A":
            water-=gen
            heat-=gen*(LV+CPV*t[room])
            if buffer:
                material,=[k for k in x if k.endswith("_mx")]
                transfer=.005*(x[room]-x[material])
                water+=transfer
                material_error=18/DT*(x[material]-prev(x[material],.010))-transfer
                assert np.max(np.abs(material_error))<1e-7
        for a,b in EDGES:
            if room not in (a,b):
                continue
            sign=1 if room==a else -1
            q=sign*m[f"{a}->{b}"]
            air+=q
            up=b if room==a else a
            water+=np.maximum(q,0)*x[room]+np.minimum(q,0)*x[up]
            heat+=np.maximum(-q,0)*(h(room)-h(up))
        maxbalance=np.maximum(maxbalance,[np.max(abs(heat)),np.max(abs(water)),np.max(abs(air))])
        # The manufactured inputs are well below saturation; independent
        # approximate RH suffices as an extra sanity check, not solver tolerance.
        pv=101325*x[room]/(.622+x[room])
        ps=610.94*np.exp(17.625*t[room]/(t[room]+243.04))
        rh.append(float(np.max(100*pv/ps)))
    assert (maxbalance < np.array([.02,1e-7,2e-6])).all(),maxbalance
    assert max(rh)<99.,rh
    keys=[*ROOMS]+([material] if buffer else [])
    return {"balance":maxbalance.tolist(),"max_wall":max_wall,"max_rh":max(rh),
            "states":{ "T":np.stack([t[k] for k in ROOMS]),
                      "X":np.stack([x[k] for k in keys]), "P":np.stack([p[k] for k in ROOMS]),
                      "W":np.stack([layer[w] for _,_,walls in wall_panels(count) for w in walls])}}


def run(exe, prepared, case, mode, verbose=False):
    balance,count=case
    m,gen=prepared
    m["simulation"].setdefault("log",{})["verbosity"]=int(verbose)
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if mode!="sequential":
        env["VTSIMNX_BETA_MOIST_PT"]=mode
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp)
        (root/"input.json").write_text(json.dumps(m,allow_nan=False))
        start=time.monotonic()
        proc=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                            check=False,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,timeout=600)
        if proc.returncode != 0:
            raise RuntimeError(f"solver exit {proc.returncode}: {proc.stdout.decode(errors='replace')[-4000:]}")
        seconds=time.monotonic()-start
        meta=json.loads((root/"out.json").read_bytes())
        if meta.get("status")!="ok":
            raise RuntimeError(meta.get("error", proc.stdout.decode(errors="replace")[-2000:]))
        art=root/meta["artifact_dir"]
        result=audit(art,meta,balance,count,gen,len(gen),m)
        result["seconds"]=seconds
        if verbose:
            log=(art/meta.get("log_file","solver.log")).read_text(errors="replace")
            result["trials"]=log.count(f"[beta-coupling] {mode} accepted=")
            result["accepted"]=log.count(f"[beta-coupling] {mode} accepted=1")
            trials=[line for line in log.splitlines() if f"[beta-coupling] {mode} accepted=1" in line]
            assert any(f"walls={count} " in line and "xEliminated=3 " in line and "reused=1 " in line
                       for line in trials), trials[:4]
            result["reuse"]=sum("reused=1 " in line for line in trials)
        return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("solver",type=Path)
    parser.add_argument("--reference-solver",type=Path,required=True)
    parser.add_argument("--length",type=int,default=N)
    parser.add_argument("--output",type=Path,default=Path("wall-ptx-annual.json"))
    parser.add_argument("--walls",nargs="+",type=int,default=[4,96,480,960,1440])
    parser.add_argument("--balances",nargs="+",default=["volume","mass"],choices=["volume","mass"])
    args=parser.parse_args()
    exe=args.solver.resolve()
    variants={"sequential":(exe,"sequential"),
              "ptx_before":(args.reference_solver.resolve(),"newton_moist_coupled"),
              "ptx_after":(exe,"newton_moist_coupled")}
    rows=[]
    for case in itertools.product(args.balances,args.walls):
        prepared=model(*case,args.length)
        results={mode:[] for mode in MODES}
        for modes in (MODES,MODES[::-1]):
            for label in modes:
                binary,mode=variants[label]
                result=run(binary,prepared,case,mode)
                if results[label]:
                    previous=results[label][0]["states"]
                    repeat={k:float(np.max(abs(result["states"][k]-v))) for k,v in previous.items()}
                    assert repeat["T"]<.01 and repeat["W"]<.01 and repeat["X"]<1e-6 and repeat["P"]<.01,(case,label,repeat)
                    result["repeat_difference"]=repeat
                    result.pop("states")
                results[label].append(result)
        ref=results["sequential"][0]["states"]
        row={"case":case,"modes":{}}
        for mode,values in results.items():
            diff={k:float(np.max(abs(values[0]["states"][k]-v))) for k,v in ref.items()}
            assert diff["T"]<.01 and diff["W"]<.01 and diff["X"]<1e-6 and diff["P"]<.01,(case,mode,diff)
            row["modes"][mode]={"seconds":statistics.median(v["seconds"] for v in values),
                                "max_balance":list(np.max([v["balance"] for v in values],axis=0)),
                                "max_rh":max(v["max_rh"] for v in values),
                                "max_wall_residual":max(v["max_wall"] for v in values),"difference":diff,
                                "repeat_difference":values[1]["repeat_difference"]}
        for label in ("ptx_before","ptx_after"):
            binary,mode=variants[label]
            verbose=run(binary,prepared,case,mode,verbose=True)
            row["modes"][label].update(trials=verbose["trials"],accepted=verbose["accepted"],
                                       wall_factor_reuses=verbose["reuse"])
            assert verbose["accepted"]>0,(case,label)
            del verbose
        assert row["modes"]["ptx_after"]["trials"] <= row["modes"]["ptx_before"]["trials"],row
        rows.append(row)
        print(json.dumps(row),flush=True)
        args.output.write_text(json.dumps(rows,indent=2)+"\n")


if __name__=="__main__":
    main()
