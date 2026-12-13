"""Performance history tests: hard-fail on LU/aircon count regressions; warn on wall-clock."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

import app.solver_runner as sr

from tests_py.perf.measure import BASELINES_PATH, compare_to_baseline, run_all_benches

requires_solver = pytest.mark.skipif(
    not Path(sr.SOLVER_EXE).exists(),
    reason="solver binary not found",
)


@pytest.mark.perf
@requires_solver
def test_perf_representative_history(tmp_path, monkeypatch):
    """Run representative benches and gate on deterministic count metrics.

    Wall-clock / memory / artifact size regressions are logged as warnings.
    LU factorize and aircon recompute count regressions fail the test.
    """
    monkeypatch.setattr(sr, "BASE_DIR", tmp_path)
    report = run_all_benches(tmp_path)

    out_dir = Path(__file__).resolve().parent / "history"
    out_dir.mkdir(parents=True, exist_ok=True)
    local_path = tmp_path / "perf_report.json"
    local_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    snap = out_dir / "last_local_report.json"
    try:
        snap.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    except OSError:
        pass

    print("\n=== perf report ===")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    assert report["cases"], "no perf cases measured"
    for case in report["cases"]:
        assert case["solver_wall_ms"] >= 0
        assert case["artifact_size_bytes"] > 0

    assert BASELINES_PATH.is_file(), f"baseline missing at {BASELINES_PATH}"
    baseline = json.loads(BASELINES_PATH.read_text(encoding="utf-8"))
    warnings, failures = compare_to_baseline(report, baseline)
    if warnings:
        print("\n=== perf regression WARNINGS (wall-clock / memory; non-fatal) ===")
        for w in warnings:
            print(f"WARNING: {w}")
    if failures:
        print("\n=== perf regression FAILURES (LU / aircon counts) ===")
        for f in failures:
            print(f"FAIL: {f}")
    if not warnings and not failures:
        print("\n=== perf: no large regressions vs baseline ===")

    assert not failures, "; ".join(failures)
