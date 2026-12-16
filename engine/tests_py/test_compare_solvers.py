"""engine/tools/compare_solvers.py：記録用の入口と、比較の判定。ソルバは小さな代役を使う。"""
import importlib.util
import json
import os
from pathlib import Path
import stat
import subprocess
import sys

import numpy as np
import pytest

TOOL = Path(__file__).resolve().parents[1] / "tools/compare_solvers.py"
spec = importlib.util.spec_from_file_location("compare_solvers", TOOL)
tool = importlib.util.module_from_spec(spec)
sys.modules["compare_solvers"] = tool
spec.loader.exec_module(tool)

FAKE = """#!{python}
import array, json, os, sys
value = json.load(open(sys.argv[1]))["value"] + {offset}
if {fail_above} < value:
    json.dump({{"status": "error", "error_code": "DidNotConverge"}}, open(sys.argv[2], "w"))
    sys.exit(1)
os.mkdir("artifacts")
for name in ("thermal.temperature", "aircon.power"):
    with open(f"artifacts/{{name}}.f32.bin", "wb") as stream:
        array.array("f", [20.0, value]).tofile(stream)
json.dump({{"status": "ok", "metrics": {{"coupled_iterations": 5}}}}, open(sys.argv[2], "w"))
"""


def fake_solver(path: Path, offset=0.0, fail_above=1e9) -> Path:
    path.write_text(FAKE.format(python=sys.executable, offset=offset, fail_above=fail_above))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def make_case(cases: Path, stem: str, value: float) -> None:
    cases.mkdir(exist_ok=True)
    (cases / f"{stem}.json").write_text(json.dumps({"value": value}))
    (cases / f"{stem}.name").write_text(f"tests_py/test_x.py::test_{stem} (call)\n")


def report(tmp_path, base, head):
    return tool.summarize(tool.compare(tmp_path / "cases", base, head, jobs=2))


def test_identical_outputs(tmp_path):
    make_case(tmp_path / "cases", "a", 1.0)
    make_case(tmp_path / "cases", "house-00", 2.0)
    solver = fake_solver(tmp_path / "solver")
    text, failed = report(tmp_path, solver, solver)
    assert not failed
    assert "結果は変わりません（2 件が完全一致）" in text


def test_changed_outputs_are_reported_but_do_not_fail(tmp_path):
    make_case(tmp_path / "cases", "a", 1.0)
    make_case(tmp_path / "cases", "house-00", 2.0)
    text, failed = report(tmp_path, fake_solver(tmp_path / "base"), fake_solver(tmp_path / "head", offset=0.5))
    assert not failed
    assert "結果が変わります（2 件中 2 件）" in text
    assert "| test_a | 0.5 | 0.5 | 0 | 0 |" in text
    # 電力の合計は 22 → 22.5
    assert "| 0.5 | 0.5 | +2.273 % | 5 |" in text


def test_new_failure_is_an_error_and_repair_is_not(tmp_path):
    make_case(tmp_path / "cases", "a", 1.0)
    make_case(tmp_path / "cases", "b", 9.0)
    good, strict = fake_solver(tmp_path / "good"), fake_solver(tmp_path / "strict", fail_above=5.0)
    text, failed = report(tmp_path, good, strict)
    assert failed
    assert "計算できなくなったものが 1 件" in text
    assert "test_b：DidNotConverge" in text
    text, failed = report(tmp_path, strict, good)
    assert not failed
    assert "計算できるようになったもの：1 件" in text
    text, failed = report(tmp_path, strict, strict)
    assert not failed
    assert "（1 件が完全一致、1 件は前後とも計算エラー）" in text


def test_difference_handles_missing_and_nonfinite_values():
    a = np.array([1.0, np.nan])
    assert tool.largest_difference(a, a.copy()) == 0.0
    assert tool.largest_difference(a, np.array([1.0, 2.0])) == float("inf")
    assert tool.largest_difference(a, None) == float("inf")
    assert tool.largest_difference(a, np.array([1.0])) == float("inf")


@pytest.mark.skipif(os.name != "posix", reason="sh を使う")
def test_record_keeps_each_input_once_and_restore_puts_the_solver_back(tmp_path):
    solver = fake_solver(tmp_path / "solver")
    original = solver.read_text()
    cases = tmp_path / "recorded cases"
    tool.record(solver, cases)
    for number, value in enumerate((1.0, 1.0, 3.0)):
        work = tmp_path / f"run{number}"
        work.mkdir()
        (work / "in.json").write_text(json.dumps({"value": value}))
        (work / "in.series.f64.bin").write_bytes(b"series")
        subprocess.run([str(solver), "in.json", "out.json"], cwd=work, check=True,
                       env={**os.environ, "PYTEST_CURRENT_TEST": "tests_py/test_x.py::test_it (call)"})
        assert json.loads((work / "out.json").read_text())["status"] == "ok"
    assert len(list(cases.glob("*.json"))) == 2
    assert len(list(cases.glob("*.series.f64.bin"))) == 2
    assert {p.read_text().strip() for p in cases.glob("*.name")} == {"tests_py/test_x.py::test_it (call)"}
    tool.restore(solver)
    assert solver.read_text() == original
