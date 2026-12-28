"""Metadata is present for successful and failed solves, with no secret values."""
import json
import re
from pathlib import Path

import pytest

from tests_py.test_convergence_safety import isolated_solver, run_case  # noqa: F401
import app.solver_runner as sr


@pytest.mark.parametrize("source_temp,expected", [(20.0, "ok"), (1000.0, "error")])
def test_solver_provenance(isolated_solver, monkeypatch, source_temp, expected):
    monkeypatch.delenv("VTSIMNX_BETA_COUPLING", raising=False)
    monkeypatch.setenv("VTSIMNX_CRIEPI_LIFT_GUARD", "0")
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "newton_moist_coupled")
    retired = {
        "VTSIMNX_HEAT_SPEED", "VTSIMNX_STARTUP_FLOOR", "VTSIMNX_HEATING_CAPACITY_RESPONSE",
        "VTSIMNX_RH95_FIRST", "VTSIMNX_RH95_AFTER_FAN",
    }
    for key in retired:
        monkeypatch.setenv(key, "0")
    monkeypatch.setenv("VTSIMNX_AIRCON_PROFILE", "")
    monkeypatch.setenv("VTSIMNX_API_KEY", "test-secret-not-in-output")
    output = run_case(source_temp=source_temp)
    assert output["status"] == expected
    meta = output["solver_provenance"]
    assert meta["environment"]["VTSIMNX_BETA_COUPLING"] is None
    assert meta["environment"]["VTSIMNX_BETA_MOIST_PT"] == "newton_moist_coupled"
    assert meta["coupling_default_policy"] == "newton_small_dry_or_passive_moist"
    assert meta["environment"]["VTSIMNX_CRIEPI_LIFT_GUARD"] == "0"
    assert retired.isdisjoint(meta["environment"])
    assert meta["environment"]["VTSIMNX_AIRCON_PROFILE"] == ""
    assert 0 < meta["fan_ratio_tolerance"] <= meta["fan_trial_ratio_tolerance"]
    assert meta["klu_available"] is False
    assert meta["git_revision"] is None or re.fullmatch(r"[0-9a-f]{40,64}", meta["git_revision"])
    assert meta["git_tracked_dirty"] in (True, False, None)
    assert "VTSIMNX_API_KEY" not in meta["environment"]
    assert "test-secret-not-in-output" not in json.dumps(meta)
    manifest = sr.resolve_artifact_path(output["artifact_dir"]) / "manifest.json"
    assert json.loads(manifest.read_text())["output"]["solver_provenance"] == meta


def test_solver_env_documentation_matches_allowlist():
    root = Path(__file__).resolve().parents[1]
    header = (root / "solver/app/solver_provenance.h").read_text()
    header += (root / "solver/core/coupling_options.h").read_text()
    documented = (root / "docs/solver_env_vars.md").read_text()
    names = set(re.findall(r'"(VTSIMNX_[A-Z0-9_]+)"', header))
    assert names == set(re.findall(r'\x60(VTSIMNX_[A-Z0-9_]+)\x60', documented))
