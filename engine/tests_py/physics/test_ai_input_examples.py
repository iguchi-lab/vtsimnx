"""examples/ai_input の雛形が、検査と build だけでなく本計算まで通ること。"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

import app.solver_runner as sr
from app.builder import build_config

from .conftest import requires_solver

pytestmark = [pytest.mark.physics, requires_solver]

AI_INPUT_DIR = Path(__file__).resolve().parents[3] / "examples" / "ai_input"
EXAMPLES = sorted(p.name for p in AI_INPUT_DIR.glob("*.json"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_ai_input_example_solves(solver_workdir, name):
    config = build_config(json.loads((AI_INPUT_DIR / name).read_text(encoding="utf-8")), output_path=None)
    out = sr.run_solver(config, run_id=Path(name).stem, write_manifest=False)
    assert out["status"] == "ok", out.get("error")


def test_two_room_pressure_co2_balance(solver_workdir):
    raw = json.loads((AI_INPUT_DIR / "two_room_pressure_co2.json").read_text(encoding="utf-8"))
    from app.schemas.request import SimulationRequest
    from app.services.inspect import inspect_config
    req = SimulationRequest.model_validate({"config": raw, "unknown_keys": "error"})
    assert inspect_config(req)["ok"]
    config = build_config(raw, output_path=None)
    out = sr.run_solver(config, run_id="two_room_balance", write_manifest=False)
    assert out["status"] == "ok", out.get("error")
    assert out["metrics"]["solve_timesteps"] == 5
    artifact = sr.resolve_artifact_path(out["artifact_dir"])
    schema = json.loads((artifact / "schema.json").read_text())["series"]
    def series(name, key):
        keys = schema[name.replace(".", "_")]["keys"]
        data = np.fromfile(artifact / (name + ".f32.bin"), dtype="<f4").reshape(-1, len(keys))
        return data[:, keys.index(key)]
    q = [series("vent.mass_flow_rate", k) for k in ("out_high->A", "A->B", "B->out_low")]
    assert all(np.all(x > 0) for x in q)
    assert max(np.max(np.abs(q[0] - q[1])), np.max(np.abs(q[1] - q[2]))) <= 1e-6
    a, b = (series("concentration.c", k) for k in ("A", "B"))
    assert np.all(a >= 420) and np.all(a <= 1000) and a[-1] < a[0]
    assert np.all(b >= 420) and np.all(b <= 1000) and np.max(b) > 420


@pytest.mark.parametrize("system", ["individual", "central"])
def test_standard_house_opening_cli(tmp_path, system):
    root = AI_INPUT_DIR.parents[1]
    target = tmp_path / system
    env = dict(os.environ, PYTHONPATH=os.pathsep.join((str(root), str(root / "engine"))))
    subprocess.run([sys.executable, str(AI_INPUT_DIR / "standard_house_opening_sensitivity.py"),
                    str(target), "--system", system], cwd=root, env=env, check=True, timeout=180)
    summary = json.loads((target / "summary.json").read_text(encoding="utf-8"))
    assert summary["base"]["input_sha256"] != summary["area_050"]["input_sha256"]
    for case in ("base", "area_050"):
        assert (target / case / "artifact" / "schema.json").is_file()
        assert summary[case]["electricity_kWh"] > 0
        assert all(r["mass_residual_kg_s"] <= 1e-6 and r["heat_residual_W"] <= .01
                   and r["water_residual_kg_s"] <= 1e-8 for r in summary[case]["rooms"].values())
