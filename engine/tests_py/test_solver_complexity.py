"""#422 で分割した関数の分岐とブロックの深さを監視する。

C++ は選定した定義に限る字句上の近似。初期化子とラムダの波括弧も数える。
関数の移動や正当な増加時は、対象と上限をレビューで更新する。
"""
import ast
from pathlib import Path
import re

import pytest

ENGINE = Path(__file__).resolve().parents[1]
DRY = "core/dry_coupling.cpp"
AC = "aircon/aircon_controller.cpp"
ONOFF = "aircon/aircon_onoff.cpp"
# ファイル、定義の先頭、分岐数+1、関数本体を含む最大深さ
LIMITS = [
    (DRY, "Evaluation evaluate", 15, 4),
    (DRY, "static Result solveTrial", 40, 4),
    (DRY, "bool tryPrediction", 26, 3),
    (DRY, "bool addCoilConstraint", 13, 4),
    (DRY, "bool evaluateDuctFan", 9, 2),
    (DRY, "bool verifyDirect", 21, 3),
    (DRY, "bool commitDirect", 13, 2),
    (DRY, "Action check", 18, 4),
    (AC, "AirconController::collectAirconDataValues", 3, 1),
    (AC, "AirconController::tryCollectAirconDataValues", 15, 3),
    (AC, "AirconController::collectHeatOutputs", 4, 3),
    (AC, "AirconController::collectRoomOutputs", 3, 2),
    (ONOFF, "DurationGuardResult applyMinOnOffDuration", 4, 2),
    (ONOFF, "Decision decideFromTemperature", 6, 2),
    ("simulation_runner.cpp", "static void runTimestepAttempt", 115, 7),
]

# コメントとリテラル内の分岐記号を除外する。
IGNORE = re.compile(r"""/\*.*?\*/|//[^\n]*|R"([^ ()\\\s]*)\(.*?\)\1"|"(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'""", re.S)
TOKEN = re.compile(r"\b(?:if|case|for|while|catch)\b|&&|\|\||[?{}]")


def cpp_metrics(source, signature):
    code = IGNORE.sub(" ", source)
    pattern = r"\b" + r"\s+".join(map(re.escape, signature.split())) + r"\s*\([^;{}]*\)\s*(?:const\s*)?\{"
    matches = list(re.finditer(pattern, code))
    assert len(matches) == 1, f"Expected one definition of {signature}, found {len(matches)}"
    score = depth = peak = 1
    for token in TOKEN.finditer(code, matches[0].end()):
        if token[0] == "{":
            depth += 1
            peak = max(peak, depth)
        elif token[0] == "}":
            depth -= 1
            if depth == 0:
                return score, peak
        else:
            score += 1
    raise AssertionError(f"Unclosed definition of {signature}")


@pytest.mark.parametrize("path,signature,branches,nesting", LIMITS)
def test_solver_complexity(path, signature, branches, nesting):
    source = (ENGINE / "solver" / path).read_text(encoding="utf-8")
    score, peak = cpp_metrics(source, signature)
    assert score <= branches
    assert peak <= nesting


def test_scanner():
    source = """void f() { // if {
        auto a = R"(if (") { && })"; /* while ? */
        if (x && y) { z = x ? '}' : '{'; }
    } void g() { if (x) {} }"""
    assert cpp_metrics(source, "void f") == (4, 2)
    with pytest.raises(AssertionError, match="Expected one definition"):
        cpp_metrics(source * 2, "void f")


@pytest.mark.parametrize("file,name,limit", [
    ("solver_runner.py", "run_solver", 23),
    ("solver_invocation.py", "invoke_solver", 14),
])
def test_python_solver_branches(file, name, limit):
    tree = ast.parse((ENGINE / "app" / file).read_text(encoding="utf-8"))
    func, = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name]
    decisions = (ast.If, ast.IfExp, ast.For, ast.While, ast.ExceptHandler, ast.comprehension)
    score = 1
    for node in ast.walk(func):
        if isinstance(node, decisions):
            score += 1
        elif isinstance(node, ast.BoolOp):
            score += len(node.values) - 1
    assert score <= limit
