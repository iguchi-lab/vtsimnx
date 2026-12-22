"""Fail-fast PTX binary, exhaustive case runner. Diagnostics only, #416."""
import json
from pathlib import Path
import math
import subprocess
import sys
import tempfile


def record(row):
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    print("PTX_RESULT", line, flush=True)
    with open("results.jsonl", "a", encoding="utf8") as f:
        f.write(line+"\n")


def regression():
    from engine.tools import compare_solvers as cs
    rows = cs.compare(Path("cases"), Path("base/vtsimnx_solver").resolve(),
                      Path("strict/vtsimnx_solver").resolve(), 4)
    for r in rows:
        record(dict(key=r.input_id, name=r.name, base=r.base.ok, ok=r.head.ok,
                    error=r.head.error, base_error=r.base.error, diagnostic=r.head.diagnostic,
                    changed=bool(r.changed), differences={k:v if math.isfinite(v) else "inf" for k,v in r.differences.items()}))
    print("COUNT", len(rows))


def tokyo():
    from scripts.verify_tokyo_matrix import audit, prepare, tokyo_annual
    from scripts.paired_tokyo import verify_weather
    verify_weather()
    weather = tokyo_annual.weather()
    system, gap = sys.argv[1], float(sys.argv[2])
    exe = Path("strict/vtsimnx_solver").resolve()
    for density in ("dry", "moist"):
        grades = range(4,8) if density=="dry" else {0:[7],8:[4]}.get(gap,[])
        for grade in grades:
            for method in ("sensible","enthalpy"):
                model=prepare(weather,system,grade,gap)
                sim=model["simulation"]
                sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=method=="enthalpy"
                sim.setdefault("log",{})["verbosity"]=1
                if density=="moist":
                    sim.update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
                row=dict(system=system,gap=gap,grade=grade,density=density,method=method)
                with tempfile.TemporaryDirectory() as tmp:
                    root=Path(tmp)
                    (root/"input.json").write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
                    try:
                        p=subprocess.run([exe,"input.json","output.json"],cwd=root,capture_output=True,timeout=900)
                    except subprocess.TimeoutExpired:
                        record(dict(row,ok=False,physical=False,error="timeout"))
                        continue
                    # Separate diagnostic only: count numerical retries
                    # and observe subsequent outer commands; no audit changes.
                    from collections import deque
                    events=deque(maxlen=20)
                    continuation=0
                    for log in root.rglob("solver.log"):
                        for line in log.open(errors="replace"):
                            if "PTX numerical fan continuation:" in line:
                                continuation += 1
                                events.append(line.strip())
                            elif continuation and ("DUCT_CENTRAL風量補正" in line or "[PTX numerical retry]" in line):
                                events.append(line.strip())
                    print("PTX_FAN_TRACE",json.dumps(dict(row,retries=continuation,events=list(events)),ensure_ascii=False),flush=True)
                    out=root/"output.json"
                    meta=json.loads(out.read_bytes()) if out.exists() else {}
                    if meta.get("status")!="ok":
                        err=meta.get("error") or p.stderr.decode(errors="replace")[-400:] or str(p.returncode)
                        last=trial=check=fan=cap=""
                        rejected=[]
                        for log in root.rglob("solver.log"):
                            for line in log.open(errors="replace"):
                                if "[ts=" in line: last=line
                                if "[beta-coupling]" in line: trial=line.strip()
                                if "受入検査" in line: check=line.strip()
                                if "[PTX demand]" in line: fan=line.strip()
                                if "[PTX rejection linearization]" in line: rejected.append(line.strip())
                                if "最大処理熱量=" in line: cap=line.strip()
                        record(dict(row,ok=False,physical=False,error=err,last=last[:220],trial=trial[-460:],check=check[-240:],fan=fan[-220:],cap=cap[-250:],linearization_events=len(rejected),linearization=rejected[-10:]))
                        continue
                    try:
                        a=audit(model,out)
                    except Exception as exc:
                        record(dict(row,ok=True,physical=False,audit_error=f'{type(exc).__name__}: {exc}'))
                        continue
                    over=sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values()
                             for m in ("heating","cooling"))
                    valid=not (over or a["supersat"] or a["air_excess"] or a["coil_W"]>.1 or
                               any(v>t for v,t in zip(a["balances"],(.01,1e-8,1e-6))))
                    record(dict(row,ok=True,physical=valid,balances=a["balances"],coil=a["coil_W"],over=over))


if __name__=="__main__":
    regression() if sys.argv[1]=="regression" else tokyo()
