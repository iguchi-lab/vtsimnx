"""Run the same synthetic 05p input through two solver builds (#395).

PYTHONPATH=.:engine python -m scripts.compare_release_power OLD_SOLVER NEW_SOLVER
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np

import vtsimnx as vt
from app.builder import build_config
from examples import standard_house_05p
from tools.compare_solvers import synthetic_weather


def annual_input():
    with patch.object(vt, "read_hasp", return_value=synthetic_weather()):
        raw = standard_house_05p.build_input_data(Path("synthetic"), gap_scale=1)
    model = build_config(raw, output_path=None)
    sim = model["simulation"]
    sim.setdefault("log", {})["verbosity"] = 0
    if (sim["index"]["timestep"], sim["warmup"]["steps"], sim["index"]["length"]) != (3600, 408, 9168):
        raise ValueError("Expected 408 warmup and 8760 hourly evaluation steps")
    return json.dumps(model, allow_nan=False, ensure_ascii=False).encode()


def run(solver, data):
    env = {k: v for k, v in os.environ.items() if not k.startswith("VTSIMNX_")}
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        (work / "input.json").write_bytes(data)
        subprocess.run([str(solver), "input.json", "out.json"], check=True,
                       cwd=work, env=env, stdout=subprocess.DEVNULL)
        out = json.loads((work / "out.json").read_bytes())
        if out["status"] != "ok":
            raise RuntimeError(out.get("error", out["status"]))
        power = np.fromfile(work / out["artifact_dir"] / "aircon.power.f32.bin", "<f4")
        if power.size != 9168 or not np.isfinite(power).all() or (power < 0).any():
            raise ValueError("Invalid hourly single-unit power")
        return {"binary_sha256": hashlib.sha256(solver.read_bytes()).hexdigest(),
                "kWh": power[408:].sum(dtype=float) / 1000}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("old", type=Path)
    parser.add_argument("new", type=Path)
    args = parser.parse_args()
    paths = [p.resolve(strict=True) for p in (args.old, args.new)]
    data = annual_input()
    old, new = [run(path, data) for path in paths]
    print(json.dumps({"input_sha256": hashlib.sha256(data).hexdigest(),
                      "old": old, "new": new, "delta_kWh": new["kWh"] - old["kWh"]},
                     allow_nan=False, indent=2))


if __name__ == "__main__":
    main()
