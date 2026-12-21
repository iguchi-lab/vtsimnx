"""Replay the normal solver corpus with experimental native LM physical acceptance."""
import hashlib,json,os,shutil,sys
from dataclasses import asdict
from pathlib import Path
from engine.tools import compare_solvers as c
base,head,cases=map(lambda p:Path(p).resolve(),sys.argv[1:])
os.environ["VTSIMNX_LM_PHYSICAL"]="1"
rows=c.compare(cases,base,head,2)
report,broken=c.summarize(rows)
Path("lm-corpus.md").write_text(report)
missing=[r.name for r in rows if r.head.ok and r.head.ceres_calls is None]
remaining=[r for r in rows if r.head.ok and (r.head.ceres_calls or 0)>0]
data=dict(total=len(rows),same=sum(r.base.ok and r.head.ok and not r.changed for r in rows),
    changed=sum(bool(r.changed) for r in rows),both_errors=sum(not r.base.ok and not r.head.ok for r in rows),
    broken=sum(r.base.ok and not r.head.ok for r in rows),
    ceres_base=sum(r.base.ceres_calls or 0 for r in rows),ceres_head=sum(r.head.ceres_calls or 0 for r in rows),
    missing_metrics=missing,remaining=[dict(name=r.name,input_id=r.input_id,calls=r.head.ceres_calls) for r in remaining],
    binary_sha256={k:hashlib.sha256(p.read_bytes()).hexdigest() for k,p in (("base",base),("head",head))},
    results=[asdict(r) for r in rows])
Path("lm-corpus.json").write_text(json.dumps(data,ensure_ascii=False,allow_nan=False,indent=1))
for r in rows:
    if (r.head.ceres_calls or 0)>0 or (r.base.ok and not r.head.ok):
        dest=Path("lm-leftovers");dest.mkdir(exist_ok=True)
        for p in cases.glob(r.input_id+".*"): shutil.copy(p,dest/p.name)
print(json.dumps({k:v for k,v in data.items() if k not in ("results","binary_sha256")},ensure_ascii=False))
if broken or missing or remaining: raise SystemExit(1)
