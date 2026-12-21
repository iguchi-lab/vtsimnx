"""#460: paired annual pressure refinement validation, identical Tokyo inputs."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile
import time

import numpy as np
from .paired_tokyo import verify_weather, pressure_counts
from .verify_tokyo_matrix import audit, prepare, tokyo_annual

MODE = "newton_moist_coupled"


def run(exe, root, model, mode, detailed=False):
    root.mkdir()
    # Only the untimed diagnostic run changes log verbosity.
    if detailed:
        model = json.loads(json.dumps(model))
        model["simulation"].setdefault("log", {})["verbosity"] = 1
    (root / "input.json").write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    with (root/"stderr.txt").open("w") as err:
        start=time.perf_counter()
        proc=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                            stdout=subprocess.DEVNULL,stderr=err,timeout=1800)
        elapsed=time.perf_counter()-start
    out=root/"out.json"
    if proc.returncode or not out.exists():
        raise RuntimeError(f"{mode} failed: {(root/'stderr.txt').read_text()[-3000:]}")
    meta=json.loads(out.read_bytes())
    if meta["status"]!="ok":
        raise RuntimeError(str(meta.get("error",meta["status"])))
    counts=Counter()
    if detailed:
        log=root/meta["artifact_dir"]/meta.get("log_file","solver.log")
        with log.open(errors="replace") as src:
            for line in src:
                if f"[beta-coupling] {MODE} accepted=" not in line: continue
                counts["trials"]+=1
                if "accepted=1" in line:
                    counts["accepted"]+=1
                    active=re.search(r"setpoints=(\d+)",line)
                    if active:
                        counts["accepted_active"]+=int(int(active[1])>0)
                        counts["active_coils"]+=int(active[1])
                else:
                    counts["rejected"]+=1
                    why=re.search(r"reason=(\S+)",line)
                    if why: counts["reject_"+why[1]]+=1
    return elapsed,out,dict(counts)
def compare(model, base, head):
    def artifacts(out):
        meta = json.loads(out.read_bytes())
        path = out.parent/meta["artifact_dir"]
        return path, json.loads((path/"schema.json").read_bytes())["series"]
    pa, sa = artifacts(base)
    pb, sb = artifacts(head)
    assert sa == sb, "Series schema differs"
    files = sorted(p.name for p in pa.glob("*.f32.bin"))
    assert files == sorted(p.name for p in pb.glob("*.f32.bin"))
    diffs = {}
    warmup = model["simulation"]["warmup"]["steps"]
    for name in files:
        if not (pa/name).stat().st_size:
            continue
        key = name.removesuffix(".f32.bin").replace(".", "_")
        keys = sa[key]["keys"]
        a = np.memmap(pa/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        b = np.memmap(pb/name, "<f4", "r").reshape(-1,len(keys))[warmup:]
        assert a.shape == b.shape and a.shape[0] == 8760
        largest, ss, col, hour = 0., 0., 0, 0
        for start in range(0,len(a),256):
            va, vb = a[start:start+256], b[start:start+256]
            assert np.isfinite(va).all() and np.isfinite(vb).all()
            delta = vb.astype(float)-va.astype(float)
            absd = abs(delta)
            k = np.unravel_index(absd.argmax(),absd.shape)
            if absd[k] > largest:
                largest, hour, col = float(absd[k]), start+int(k[0]), int(k[1])
            ss += float(np.square(delta).sum())
        result = {"max_abs": largest, "rmse": float(np.sqrt(ss/a.size)),
                  "max_key": keys[col], "evaluation_hour": hour}
        if key in ("thermal_temperature", "humidity_x"):
            rooms = {n["key"] for n in model["nodes"] if n.get("v",0)>0 and
                     all(n.get(k) for k in ("calc_p","calc_t","calc_x"))}
            cols = [keys.index(k) for k in sorted(rooms)]
            room_delta = b[:,cols].astype(float)-a[:,cols].astype(float)
            result["room_max_abs"] = float(abs(room_delta).max())
            result["room_rmse"] = float(np.sqrt(np.square(room_delta).mean()))
        if key in ("aircon_power","aircon_sensible_heat","aircon_latent_heat"):
            result["annual_total_base_kWh"] = float(a.sum(dtype=float)/1000)
            result["annual_total_head_kWh"] = float(b.sum(dtype=float)/1000)
        diffs[key] = result
    return diffs



def main():
    import sys
    system=sys.argv[1]
    verify_weather()
    model=prepare(tokyo_annual.weather(),system,4,8.)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=False
    model["simulation"].setdefault("log",{})["verbosity"]=0
    data=json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    digest=hashlib.sha256(data).hexdigest()
    print("SHARED_INPUT", system, digest, flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        outputs={}
        for key in ("baseline","native","clean"):
            exe=next(Path(key).rglob("vtsimnx_solver")).resolve()
            exe.chmod(0o755)
            root=Path(tmp)/key
            _,out,_=run(exe,root,model,key)
            assert (root/"input.json").read_bytes()==data
            outputs[key]=out
            a=audit(model,out)
            assert not (a["supersat"] or a["air_excess"])
            assert all(x<=t for x,t in zip(a["balances"],(.01,1e-8,1e-6)))
            assert a["coil_W"]<=.1
            assert not sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling"))
            assert json.loads(out.read_bytes())["metrics"]["pressure_ceres_calls"]==0
            print("TRIPLE_AUDIT",key,hashlib.sha256(exe.read_bytes()).hexdigest(),a["balances"],flush=True)
        for key in ("native","clean"):
            diff=compare(model,outputs["baseline"],outputs[key])
            assert diff and all(v["max_abs"]==0. for v in diff.values())
            print("TRIPLE_IDENTICAL",system,key,len(diff),flush=True)

if __name__=="__main__":
    main()
