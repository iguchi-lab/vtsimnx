"""Local CLI reuses API inspection/builder without HTTP imports."""
import json
from pathlib import Path
import os
import subprocess
import sys

import pytest

from app import cli
from app.schemas.response import SimulationResponse

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = ROOT / "examples" / "ai_input" / "minimal_room.json"


@pytest.mark.parametrize("mode", ["--validate-only", "--build-only"])
def test_cli_module_without_http_imports(tmp_path, mode):
    # Prevent HTTP stack imports even in the server/development environment.
    out = tmp_path / "result.json"
    script = (
        "import runpy, sys; "
        "sys.modules.update(fastapi=None, starlette=None, uvicorn=None, httpx=None); "
        "sys.argv=['app.cli', *sys.argv[1:]]; "
        "runpy.run_module('app.cli', run_name='__main__')"
    )
    env = dict(os.environ, PYTHONPATH=str(ROOT / "engine"))
    result = subprocess.run(
        [sys.executable, "-c", script, str(EXAMPLE), mode, "--output", str(out)],
        cwd=tmp_path, env=env, capture_output=True, text=True, check=False,
    )
    assert result.returncode == 0, result.stderr
    payload = json.loads(out.read_text())
    assert payload["ok"]
    if mode == "--build-only":
        assert payload["config"]["nodes"]
    else:
        assert "config" not in payload


@pytest.mark.parametrize("status, code", [("ok", 0), ("error", 1)])
def test_cli_reports_solver_status(tmp_path, monkeypatch, status, code):
    out = tmp_path / "result.json"
    monkeypatch.setattr(cli, "run_simulation_core", lambda **kw: SimulationResponse(result={"status": status}))
    assert cli.main([str(EXAMPLE), "--output", str(out)]) == code
    assert json.loads(out.read_text())["result"]["status"] == status
