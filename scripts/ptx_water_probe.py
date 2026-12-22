"""Cold-start windows. Keep the first output as history for independent checks."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json, subprocess, tempfile, time
import numpy as np
from scripts.audit_standard_rooms import audit


def probe():
    from scripts import verify_tokyo_matrix as matrix
    from engine.tools.compare_solvers import window
    from app.builder import build_config
    exe=Path('native/vtsimnx_solver').resolve(strict=True)
    weather=matrix.tokyo_annual.weather()
    failed=False
    for system,grade,gap,start,n in [('05p',7,0,4800,120),('ac4',7,0,4800,120),('ac4',7,0,1600,120),('05p',4,8,4800,120)]:
        with patch.object(matrix,'build_config',lambda raw,output_path:raw):
            raw=matrix.prepare(weather,system,grade,gap)
        model=build_config(window(raw,start,n),output_path=None)
        sim=model["simulation"]
        sim.setdefault("coupling",{})["moist_enthalpy_enabled"]=True
        sim.setdefault("log",{})["verbosity"]=1
        sim.update(ventilation_density="moist",ventilation_opening_density="upwind",ventilation_balance="mass")
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            (p/'in.json').write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
            t=time.perf_counter()
            proc=subprocess.run([str(exe),'in.json','out.json'],cwd=td,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=600)
            lines=proc.stderr.decode(errors="replace").splitlines()
            print('WATER',system,grade,gap,start,round(time.perf_counter()-t,2),flush=True)
            if not (p/'out.json').exists(): raise RuntimeError(lines[-4:])
            meta=json.loads((p/'out.json').read_bytes())
            print('RESULT',meta['status'],meta.get('error'),meta.get('metrics',{}).get('coupled_iterations'),flush=True)
            for log in p.rglob('solver.log'):
                if meta['status']!='ok':
                    data=log.read_text(errors='replace')
                    print('LAST',[l for l in data.splitlines() if 'beta-coupling' in l or 'タイムステップ終了' in l][-6:],flush=True)
                    print('TRACE',[l for l in data.splitlines() if '温度緩和' in l or '反復回数に到達' in l or '温度変化量:' in l][-8:],flush=True)
                attempts=[l for l in log.read_text(errors='replace').splitlines() if '[beta-coupling] newton_moist_coupled accepted=' in l]
                print('PTX',len(attempts),Counter(l.split('rejection=')[1].split()[0] for l in attempts),flush=True)

            if meta["status"] != "ok" or proc.returncode:
                failed=True
                continue
            assert meta["metrics"]["solve_timesteps"]==n
            rooms=[v["key"] for v in model["nodes"] if v.get("v",0)>0 and all(v.get(k) for k in ("calc_p","calc_t","calc_x"))]
            assert len(rooms)==13
            # Metadata for audit slicing only, never supplied to the solver.
            sim["warmup"]={"steps":1}
            maxima=np.max([abs(v).max(axis=1) for _,v in audit(model,p/'out.json',rooms)],axis=0)
            print("BALANCE",maxima.tolist(),flush=True)
            failed |= any(maxima > [.01,1e-8,1e-6])
    if failed: raise RuntimeError("Seasonal verification failed")


if __name__=='__main__':
    probe()
