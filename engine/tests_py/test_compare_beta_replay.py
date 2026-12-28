"""Round-trip a recorded input without invoking the real simulation."""
import os
from pathlib import Path
import re
import subprocess

import pytest

from tools import compare_solvers as cmp


def test_beta_replay(tmp_path, monkeypatch):
    solver = tmp_path / "dummy"
    solver.write_text("""#!/bin/sh
echo '{"status":"ok"}' > "$2"
echo "$VTSIMNX_BETA_COUPLING,$VTSIMNX_BETA_HVAC_CONSTRAINTS,$VTSIMNX_BETA_MOIST_PT" >> "$TRACE"
""", encoding="utf-8")
    solver.chmod(0o755)
    trace = tmp_path / "trace"
    monkeypatch.setenv("TRACE", str(trace))
    for key in cmp.BETA_KEYS:
        monkeypatch.delenv("VTSIMNX_BETA_" + key, raising=False)
    cases = tmp_path / "recorded cases"
    cmp.record(solver, cases)
    source = tmp_path / "test.json"
    source.write_text("{}", encoding="utf-8")
    for mode, data in [("auto_hvac", b"a"), ("auto_hvac", b"a"),
                       ("moist_sequential", b"a"), ("auto_hvac", b"b")]:
        source.with_suffix(".series.f64.bin").write_bytes(data)
        env = dict(os.environ, VTSIMNX_BETA_COUPLING=mode, VTSIMNX_BETA_HVAC_CONSTRAINTS="0",
                   VTSIMNX_BETA_MOIST_PT="0",
                   VTSIMNX_BETA_UNKNOWN="do-not-record")
        subprocess.run([solver, source, tmp_path / "out.json"], env=env, check=True)
    cmp.restore(solver)
    assert len(list(cases.glob("*.json"))) == 2
    assert len(list(cases.glob("*.mode"))) == 3
    assert all("do-not-record" not in p.read_text() for p in cases.glob("*.mode"))
    trace.unlink()
    monkeypatch.setenv("VTSIMNX_BETA_MOIST_PT", "0")
    results = cmp.compare(cases, solver, solver, 1)
    assert len(results) == 5 and all(r.head.ok and r.base.ok for r in results)
    assert sorted(trace.read_text().splitlines()) == sorted(
        [",,"]*4 + ["auto_hvac,0,"]*4 + [",0,0"]*2)


def test_beta_allowlist_matches_solver_provenance():
    header = Path(cmp.__file__).resolve().parents[1] / "solver/core/coupling_options.h"
    names = re.findall(r'"VTSIMNX_BETA_([A-Z_]+)"', header.read_text(encoding="utf-8"))
    assert set(names) == set(cmp.BETA_KEYS)


def test_duct_modes_replay_from_archive():
    for heat, cool, mode in (("1", "0", "heating"), ("0", "1", "cooling"),
                             ("1", "1", "both"), ("0", "0", "1")):
        flags = {"DUCT_NEWTON": "1", "DUCT_HEATING_LIMIT": heat, "DUCT_COOLING_LIMIT": cool}
        cmp.normalize_duct_flags(flags)
        assert flags == {"DUCT_NEWTON": mode}
    flags = {"DUCT_HEATING_LIMIT": "0"}
    cmp.normalize_duct_flags(flags)
    assert flags == {"DUCT_NEWTON": "0"}
    flags = {"DUCT_NEWTON": "both", "DUCT_HEATING_LIMIT": "0", "DUCT_EARLY_STOP": "0"}
    cmp.normalize_duct_flags(flags)
    assert flags == {"DUCT_NEWTON": "both"}
    with pytest.raises(ValueError, match="DUCT_EARLY_STOP"):
        cmp.normalize_duct_flags({"DUCT_EARLY_STOP": "1"})


@pytest.mark.parametrize("speed,expected", [(None, "moist_restart"), ("0", "0"), ("1", "restart")])
def test_archived_restart(speed, expected):
    flags = {"DUCT_HEATING_RESTART": "1"}
    if speed is not None:
        flags["DUCT_MIN_SPEED"] = speed
    cmp.normalize_duct_flags(flags)
    assert flags == {"DUCT_MIN_SPEED": expected}


@pytest.mark.parametrize("mode,old", [("restart", "1"), ("moist_restart", None)])
def test_restart_replay_per_binary(tmp_path, mode, old):
    key = "VTSIMNX_BETA_DUCT_MIN_SPEED"
    retired = "VTSIMNX_BETA_DUCT_HEATING_RESTART"
    env = {key: mode}
    solver = tmp_path / "solver"
    solver.write_bytes(retired.encode())
    legacy = cmp.replay_environment(solver, env)
    assert legacy[retired] == "1" and legacy.get(key) == old
    solver.write_bytes(key.encode())
    assert cmp.replay_environment(solver, env) == {key: mode}


@pytest.mark.parametrize("flags,expected", [
    ({"MOIST_PT": "0"}, {"COUPLING": "moist_sequential"}),
    ({"MOIST_PT": "newton_moist_coupled"}, {}),
    ({"MOIST_PT": "0", "COUPLING": "auto_hvac"}, {"COUPLING": "auto_hvac"}),
])
def test_archived_moist_reference(flags, expected):
    cmp.normalize_moist_flag(flags)
    assert flags == expected


def test_moist_reference_replay_per_binary(tmp_path):
    key = "VTSIMNX_BETA_COUPLING"
    old = "VTSIMNX_BETA_MOIST_PT"
    solver = tmp_path / "solver"
    env = {key: "moist_sequential"}
    solver.write_bytes(old.encode())
    assert cmp.replay_environment(solver, env) == {old: "0"}
    solver.write_bytes(key.encode())
    assert cmp.replay_environment(solver, env) == env
