"""Measure single processes and concurrent pairs, without API traffic."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

exe = Path("vtsimnx_solver").resolve()
order = ["ac4-fixed", "05p-fixed", "05p-auto", "ac4-auto"]
report = dict(cpu=next(x.split(":")[1].strip() for x in Path("/proc/cpuinfo").read_text().splitlines()
                       if x.startswith("model name")), cpus=len(os.sched_getaffinity(0)),
              binary=sha(exe), inputs={k: sha(Path(k+".json")) for k in order}, runs=[])
env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
env.update(OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")

def run(case):
    with tempfile.TemporaryDirectory() as tmp:
        wd = Path(tmp)
        start = time.monotonic()
        proc = subprocess.run([str(exe), str(Path(case+".json").resolve()), "out.json"],
                              cwd=wd, env=env, capture_output=True, timeout=600)
        end = time.monotonic()
        proc.check_returncode()
        doc = json.loads((wd/"out.json").read_bytes())
        assert doc["status"] == "ok", doc.get("error")
        metrics = doc["metrics"]
        assert metrics["solve_timesteps"] == 9168
        a = wd/doc["artifact_dir"]
        series = {f.name: sha(f) for f in sorted(a.glob("*.f32.bin"))}
        assert len(series) == 29
        return dict(case=case, seconds=end-start, start=start, end=end,
                    loop=next(t["duration_ms"]/1000 for t in doc["timings"] if t["name"]=="runSimulationLoop"),
                    counts={k:metrics.get(k) for k in ("solve_timesteps","outer_iterations",
                           "coupled_iterations","pressure_solve_calls","aircon_recalc_total")},
                    schema=sha(a/"schema.json"), files=series)

def save(rows, label):
    for r in rows:
        r["test"] = label
        print(label, r["case"], round(r["loop"],3), round(r["seconds"],3), flush=True)
    report["runs"].extend(rows)
    Path("report.tmp").write_text(json.dumps(report, indent=2))
    Path("report.tmp").replace("report.json")

for seq in (order, order[::-1]):
    for case in seq:
        save([run(case)], "single")
    with cf.ThreadPoolExecutor(2) as pool:
        save(list(pool.map(run, [c for c in seq if c.endswith("-auto")])), "parallel")
