"""Locate the first failing annual prefix without changing physical tolerances."""
import argparse
import json
import os
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from .validate_duct_ptx import prepare, MODE

def attempt(exe, balance, mode, n, dest=None):
    cfg, *_ = prepare(n,balance,2)
    cfg["simulation"].setdefault("log",{})["verbosity"] = 2 if dest else 0
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if mode=="head":
        env["VTSIMNX_BETA_MOIST_PT"]=MODE
    def execute(root):
        root.mkdir(exist_ok=True, parents=True)
        (root/"input.json").write_text(json.dumps(cfg,allow_nan=False))
        with (root/"stdout.txt").open("w") as out, (root/"stderr.txt").open("w") as err:
            process=subprocess.run([str(exe),"input.json","out.json"],cwd=root,env=env,
                                   stdout=out,stderr=err,timeout=600)
        meta=json.loads((root/"out.json").read_bytes()) if (root/"out.json").exists() else {}
        ok=process.returncode==0 and meta.get("status")=="ok"
        if dest:
            print("DIAG_META",balance,mode,n,ok,{k:meta.get(k) for k in ("status","error","artifact_dir","log_file")},flush=True)
            for p in sorted(root.rglob("*")):
                if p.is_file() and p.suffix in (".log",".txt") and not ok:
                    tail=p.read_text(errors="replace").splitlines()[-12:]
                    print("DIAG_TAIL",p.relative_to(root)," | ".join(tail)[-1800:],flush=True)
            if ok:
                art=root/meta["artifact_dir"]
                schema=json.loads((art/"schema.json").read_bytes())["series"]
                for field in ("thermal_temperature","humidity_x","vent_mass_flow_rate","vent_flow_rate","aircon_sensible_heat"):
                    if field not in meta.get("result_files",{}): continue
                    names=schema[field]["keys"]
                    data=np.fromfile(art/meta["result_files"][field],dtype="<f4").reshape(-1,len(names))
                    print("DIAG_LAST",field,json.dumps(dict(zip(names,map(float,data[-1])))),flush=True)
        return ok,meta.get("error","")
    if dest: return execute(dest)
    with tempfile.TemporaryDirectory() as tmp:
        return execute(Path(tmp))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("solver",type=Path);p.add_argument("--output",type=Path,required=True)
    args=p.parse_args();exe=args.solver.resolve(strict=True)
    args.output.mkdir(exist_ok=True,parents=True)
    for balance in ("mass","volume"):
        for mode in ("base","head"):
            good,bad=0,8760
            ok,error=attempt(exe,balance,mode,bad)
            if ok:
                print("DIAG_NO_FAILURE",balance,mode,flush=True);continue
            while bad-good>1:
                mid=(good+bad)//2
                ok,error=attempt(exe,balance,mode,mid)
                print("DIAG_PREFIX",balance,mode,mid,ok,error,flush=True)
                if ok:good=mid
                else:bad=mid
            print("DIAG_FIRST",balance,mode,good,bad,flush=True)
            if good:attempt(exe,balance,mode,good,args.output/f"{balance}-{mode}-last-good")
            attempt(exe,balance,mode,bad,args.output/f"{balance}-{mode}-first-bad")
if __name__=="__main__":main()
