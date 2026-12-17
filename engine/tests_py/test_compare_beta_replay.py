"""Round-trip a recorded input without invoking the real simulation."""
import os
import subprocess

from tools import compare_solvers as cmp


def test_beta_replay(tmp_path, monkeypatch):
    solver = tmp_path / "dummy"
    solver.write_text("""#!/bin/sh
echo '{"status":"ok"}' > "$2"
echo "$VTSIMNX_BETA_COUPLING,$VTSIMNX_BETA_HVAC_CONSTRAINTS" >> "$TRACE"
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
                   VTSIMNX_BETA_UNKNOWN="do-not-record")
        subprocess.run([solver, source, tmp_path / "out.json"], env=env, check=True)
    cmp.restore(solver)
    assert len(list(cases.glob("*.json"))) == 2
    assert len(list(cases.glob("*.mode"))) == 3
    assert all("do-not-record" not in p.read_text() for p in cases.glob("*.mode"))
    trace.unlink()
    results = cmp.compare(cases, solver, solver, 1)
    assert len(results) == 5 and all(r.head.ok and r.base.ok for r in results)
    assert sorted(trace.read_text().splitlines()) == sorted(
        [","]*4 + ["auto_hvac,0"]*4 + ["sequential_hvac,0"]*2)
