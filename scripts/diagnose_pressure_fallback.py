"""Diagnose the remaining Ceres fallback paths without changing the solver or physical tolerance."""
import argparse,json,math,os,re,subprocess,tempfile
from collections import Counter
from pathlib import Path
from .paired_tokyo import verify_weather
from .verify_tokyo_matrix import prepare,tokyo_annual
def main():
    p=argparse.ArgumentParser()
    p.add_argument("solver",type=Path);p.add_argument("--system",choices=("ac4","05p"),required=True)
    p.add_argument("--grade",type=int,required=True);p.add_argument("--method",choices=("sensible","enthalpy"),required=True)
    p.add_argument("--output",type=Path,required=True)
    a=p.parse_args();verify_weather()
    model=prepare(tokyo_annual.weather(),a.system,a.grade,0.)
    model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=a.method=="enthalpy"
    model["simulation"].setdefault("log",{})["verbosity"]=1
    env={k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);(root/"input.json").write_text(json.dumps(model,allow_nan=False))
        with (root/"stderr.txt").open("w") as err:
            sub=subprocess.run([str(a.solver.resolve(strict=True)),"input.json","out.json"],cwd=root,env=env,
                stdout=subprocess.DEVNULL,stderr=err,timeout=1800)
        if sub.returncode: raise RuntimeError((root/"stderr.txt").read_text()[-3000:])
        meta=json.loads((root/"out.json").read_bytes())
        if meta["status"]!="ok": raise RuntimeError(str(meta.get("error")))
        log=root/meta["artifact_dir"]/meta.get("log_file","solver.log")
        count=Counter(); reasons=Counter(); residual_bins=Counter()
        examples={}
        with log.open(errors="replace") as f:
            for l in f:
                if "Newton:" in l:
                    count["newton"]+=1
                    if "Newton: 未収束" in l:
                        count["failed"]+=1
                        why=re.search(r"理由=(.*?) → (?:Ceres|物理検査)",l)
                        reason=why.group(1) if why else "unknown"
                        reasons[reason]+=1
                        cost=re.search(r"cost=([0-9.eE+-]+)",l)
                        if cost:
                            norm=math.sqrt(2*float(cost.group(1)))
                            bucket=("<1e-13" if norm<1e-13 else "<1e-12" if norm<1e-12 else
                                    "<1e-10" if norm<1e-10 else "<1e-8" if norm<1e-8 else ">=1e-8")
                            residual_bins[reason+" "+bucket]+=1
                        examples.setdefault(reason,l.strip()[-800:])
                if "LM:" in l: count["LM "+l.split("LM: ",1)[-1].strip()]+=1
                if "連成収束のため勾配精密化から開始" in l: count["refine_ceres"]+=1
                if "フォールバック" in l: count["fallback_log"]+=1
        result=dict(system=a.system,grade=a.grade,method=a.method,counts=dict(count),reasons=dict(reasons),
            norm_bins=dict(residual_bins),examples=examples,metrics={k:v for k,v in meta["metrics"].items() if k.startswith("pressure_")})
        print("PRESSURE_DIAGNOSTIC",json.dumps(result,ensure_ascii=False,allow_nan=False),flush=True)
        a.output.write_text(json.dumps(result,ensure_ascii=False,indent=2))
        assert count["newton"]>0,"pressure Newton diagnostics were not written"
if __name__=="__main__":main()
