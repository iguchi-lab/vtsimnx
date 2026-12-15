"""examples/ai_input の雛形が、検査と build だけでなく本計算まで通ること。"""

import json
from pathlib import Path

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
