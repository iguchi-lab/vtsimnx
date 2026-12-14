"""Capacity-node updates change only the RHS; keep the symbolic analysis."""
from pathlib import Path
import os
import re

import pytest

from app.builder import build_config
import app.solver_runner as sr
from tests_py.perf.cases import case_thermal_rc_wall


@pytest.fixture
def solver(tmp_path, monkeypatch):
    binary = Path(os.environ.get("VTSIMNX_TEST_SOLVER", str(sr.SOLVER_EXE))).resolve()
    if not binary.is_file():
        pytest.skip("solver binary not found")
    monkeypatch.setattr(sr, "SOLVER_EXE", binary)
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)


def test_capacity_update_keeps_lu_pattern(solver, monkeypatch):
    monkeypatch.setenv("VTSIMNX_TIMINGS", "1")  # cache stats on every call
    raw = case_thermal_rc_wall()
    raw["simulation"]["log"] = {"verbosity": 2}
    out = sr.run_solver(build_config(raw, output_path=None))
    assert out["status"] == "ok", out
    log = (sr.resolve_artifact_path(out["artifact_dir"]) / "solver.log").read_text()
    stats = re.findall(r"DirectT cache stats: calls=(\d+).*?patternRebuild=(\d+).*?cholFactorize=(\d+), luFactorize=(\d+)", log)
    assert stats, log[-2000:]
    calls, pattern, chol, lu = map(int, stats[-1])
    assert calls > 1
    # The matrix is constant here: analyze once and factorize a fixed number of times
    # (not once per step); before the fix this was 12 analyses and 24 factorizations.
    assert pattern == 1, stats[-1]
    assert chol + lu <= 2, stats[-1]
