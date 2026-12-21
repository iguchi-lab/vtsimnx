"""Compare Tokyo JSON reproducibility across CPU dispatch settings. No solver changes."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

expected = {"05p":["1ebe5458469b7272a5a82cafbcc621acc14f63afd8060de9b2f9265e62750665","d4d56e82532462052ec654f575e31571198d097efbcd2a74662e99a0e46faebd"],"ac4":["06bebab4415f81a90c6dff6cfb787e2bce8a079a1b30566a2a2759f4ebdfbaaa","cbfb1e98343f181f2e05d0d0877084f81674d45fce81a398c9601ffce1c0e372"]}
if len(sys.argv)>1:
    from scripts.verify_tokyo_matrix import prepare, tokyo_annual
    for system in expected:
        model = prepare(tokyo_annual.weather(),system,4,8.)
        model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"]=False
        model["simulation"].setdefault("log",{})["verbosity"]=0
        Path(f"{system}-{sys.argv[1]}.json").write_text(json.dumps(model,ensure_ascii=False,allow_nan=False))
    raise SystemExit

def diff(a,b,stats,path=""):
    if a==b:
        return
    if isinstance(a,dict) and isinstance(b,dict) and a.keys()==b.keys():
        for k,v in a.items():
            diff(v,b[k],stats,path+"/"+str(k))
    elif isinstance(a,list) and isinstance(b,list) and len(a)==len(b):
        for i,v in enumerate(a):
            diff(v,b[i],stats,path+"/"+str(i))
    elif isinstance(a,(float,int)) and isinstance(b,(float,int)):
        stats["numbers"]+=1
        if abs(a-b)>stats["maximum"]:
            stats.update(maximum=abs(a-b),key=path,values=[a,b])
    else:
        stats["other"]+=1

modes={"default":{}, "no512":{"NPY_DISABLE_CPU_FEATURES":"AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL"},
       "scalar":{"NPY_DISABLE_CPU_FEATURES":"AVX512F,AVX512_SKX,AVX512_CLX,AVX512_CNL,AVX512_ICL,AVX2,FMA3,AVX","OPENBLAS_CORETYPE":"NEHALEM"},
       "repeat":{}}
for mode,extra in modes.items():
    subprocess.run([sys.executable,"-m","scripts.check_tokyo_serialization",mode],env={**os.environ,**extra},check=True)
for key,targets in expected.items():
    found={}
    for mode in modes:
        data=Path(f"{key}-{mode}.json").read_bytes()
        sha=hashlib.sha256(data).hexdigest()
        print("JSON_HASH",key,mode,sha,flush=True)
        if sha in targets:
            found[sha]=json.loads(data)
    if all(t in found for t in targets):
        stats=dict(numbers=0,maximum=0.,other=0)
        diff(found[targets[0]],found[targets[1]],stats)
        print("MATCHED_PAIR",key,json.dumps(stats),flush=True)
