"""Validation only. Instrument a private CI checkout, not the product."""
from collections import Counter
from pathlib import Path
from unittest.mock import patch
import json, os, sys, subprocess, tempfile, time

def instrument():
    root=Path('candidate/engine/solver/core')
    for name,start,stop in [('dry_coupling.cpp',400,698),('humidity/reduced_coil_water.h',75,178)]:
        path=root/name
        lines=path.read_text().splitlines(True)
        for i,line in enumerate(lines,1):
            if not start<=i<=stop: continue
            tag=f'ptx {"M" if name.startswith("dry") else "C"}{i}'
            line=line.replace("return false;",'return (std::fprintf(stderr,"'+tag+'\\n"),false);')
            if 'return {};' in line:
                line=line.replace('return {};','{ std::fprintf(stderr,"'+tag+'\\n"); return {}; }')
            if name.startswith('dry') and 'if (residual.lpNorm<Eigen::Infinity>()' in line:
                line='''                if (iter==31) { double change=residual.lpNorm<Eigen::Infinity>();
                    for (Vertex v : ctx.updateVertices) if (std::abs(sampled[v]-out.humidity[v])==change)
                        std::fprintf(stderr,"ptx slow %s %.4g\\n",tg[v].key.c_str(),change);
                }
'''+line
            if 'out.humidity.swap(sampled);' in line:
                line='                std::fprintf(stderr,"ptx converged %d\\n",iter+1);\n'+line
            lines[i-1]=line
        path.write_text('#include <cstdio>\n'+''.join(lines))

def probe():
    from scripts import verify_tokyo_matrix as matrix
    from engine.tools.compare_solvers import window
    from app.builder import build_config
    exe=Path('candidate/engine/build/vtsimnx_solver').resolve(strict=True)
    weather=matrix.tokyo_annual.weather()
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
            c=Counter(' '.join(l.split()[1:3]) for l in lines if l.startswith('ptx '))
            print('WATER',system,grade,gap,start,round(time.perf_counter()-t,2),c.most_common(24),flush=True)
            print('SLOW', [l for l in lines if l.startswith('ptx slow')][:4])
            if not (p/'out.json').exists(): raise RuntimeError(lines[-4:])
            meta=json.loads((p/'out.json').read_bytes())
            print('RESULT',meta['status'],meta.get('error'),meta.get('metrics',{}).get('coupled_iterations'),flush=True)
            for log in p.rglob('solver.log'):
                if meta['status']!='ok':
                    print('LAST',log.read_text(errors='replace')[-4000:],flush=True)
                attempts=[l for l in log.read_text(errors='replace').splitlines() if '[beta-coupling] newton_moist_coupled accepted=' in l]
                print('PTX',len(attempts),Counter(l.split('rejection=')[1].split()[0] for l in attempts),flush=True)

if __name__=='__main__':
    instrument() if sys.argv[1]=='instrument' else probe()
