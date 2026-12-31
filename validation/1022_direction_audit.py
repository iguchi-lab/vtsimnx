"""Replay the single strict annual failure and collect direction diagnostics."""
import importlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

probe = importlib.import_module("validation.1022_probe")
exe = Path("binaries/probe/vtsimnx_solver").resolve(strict=True)
name, model, kind = next(row for row in probe.tokyo_cases(4,"enthalpy") if row[0] == "auto-4-enthalpy-ac4-std")
env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
env.update(VTSIMNX_PROBE_SEQUENTIAL="strict", VTSIMNX_PROBE_DIRECTION_AUDIT="1")
Path("reports").mkdir(exist_ok=True)
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp)
    (root/"in.json").write_bytes(probe.dump(model))
    p=subprocess.run([str(exe),"in.json","out.json"],cwd=root,env=env,capture_output=True,timeout=1200)
    logs=p.stderr.decode(errors="replace")
    Path("reports/direction.tsv").write_text("\n".join(line for line in logs.splitlines() if line.startswith(("DIRECTION_AUDIT","SEQ_PROBE","NEWTON_PROBE")))+"\n")
    print(Path("reports/direction.tsv").read_text(),flush=True)
    assert p.returncode == 86 and "DIRECTION_AUDIT" in logs and "SEQ_PROBE" in logs, (p.returncode, logs[-1000:])
