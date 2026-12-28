"""Round-trip a recorded input without invoking the real simulation."""
import os
from pathlib import Path
import re
import subprocess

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
                       ("sequential_hvac", b"a"), ("auto_hvac", b"b")]:
        source.with_suffix(".series.f64.bin").write_bytes(data)
        env = dict(os.environ, VTSIMNX_BETA_COUPLING=mode, VTSIMNX_BETA_HVAC_CONSTRAINTS="0",
                   VTSIMNX_BETA_MOIST_PT="0" if mode == "auto_hvac" else "newton_moist_coupled",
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
        [",,"]*4 + ["auto_hvac,0,0"]*4 + ["sequential_hvac,0,newton_moist_coupled"]*2)


def test_beta_allowlist_matches_solver_provenance():
    header = Path(cmp.__file__).resolve().parents[1] / "solver/app/solver_provenance.h"
    names = re.findall(r'"VTSIMNX_BETA_([A-Z_]+)"', header.read_text(encoding="utf-8"))
    assert set(names) == set(cmp.BETA_KEYS)


def test_duct_modes_replay_on_legacy_base():
    key = "VTSIMNX_BETA_DUCT_NEWTON"
    heat = "VTSIMNX_BETA_DUCT_HEATING_LIMIT"
    cool = "VTSIMNX_BETA_DUCT_COOLING_LIMIT"
    for mode, h, c in (("heating", "1", "0"), ("cooling", "0", "1"), ("both", "1", "1")):
        env = {key: mode, heat: "0", cool: "0"}
        assert mode in cmp.allowed_modes("DUCT_NEWTON")
        assert cmp.base_environment(env) == {key: "1", heat: h, cool: c}
        assert env[key] == mode
    for env in ({}, {heat: "0"}, {key: "1", cool: "1"}, {key: "0"}):
        assert cmp.base_environment(env) == env
