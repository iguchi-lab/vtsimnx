#!/usr/bin/env bash
# Measure line/branch coverage for branch-heavy solver modules (Issue #171).
#
# Focus: pressure fallback paths, aircon capacity limiting, thermal LU fallback.
# Usage (repo root):
#   bash engine/scripts/measure_focus_coverage.sh
#   bash engine/scripts/measure_focus_coverage.sh --out /tmp/focus_coverage
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
OUT="${ROOT}/engine/coverage-focus"
BUILD_DIR="${ROOT}/engine/build-coverage"
JOBS="$(nproc 2>/dev/null || echo 2)"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out) OUT="$2"; shift 2 ;;
    --build-dir) BUILD_DIR="$2"; shift 2 ;;
    --jobs) JOBS="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,8p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

mkdir -p "$OUT"
cd "$ROOT"

# gcovr --filter matches the absolute path (regex). Branch-dense areas from #171.
FOCUS_FILTERS=(
  '.*pressure_solver_fallback.*\.cpp'
  '.*aircon_capacity\.cpp'
  '.*thermal_direct_solve\.cpp'
)

FOCUS_TEST_TARGETS=(
  vtsimnx_core
  vtsimnx_solver_cpp_test_thermal_direct_lu_fallback
  vtsimnx_solver_cpp_test_pressure_sparse_blocks
  vtsimnx_solver_cpp_test_pressure_solver_safety
  vtsimnx_solver_cpp_test_pressure_acceptance_coupling
  vtsimnx_solver_cpp_test_aircon_controller
  vtsimnx_solver_cpp_test_aircon_capacity
  vtsimnx_solver_cpp_test_simulation_control_flow
)

CTEST_REGEX='pressure_acceptance_coupling|pressure_sparse_blocks|pressure_solver_safety|thermal_direct_lu_fallback|aircon_controller|aircon_capacity|simulation_control_flow'

echo "== configure coverage build =="
cmake -S engine/solver -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Debug \
  -DVTSIMNX_BUILD_CPP_TESTS=ON \
  -DVTSIMNX_ENABLE_COVERAGE=ON \
  -DVTSIMNX_ENABLE_SANITIZERS=OFF

echo "== build focused targets =="
cmake --build "$BUILD_DIR" -j"$JOBS" --target "${FOCUS_TEST_TARGETS[@]}"

echo "== run focused CTest =="
# Clear previous counters so the report reflects this focused run only.
find "$BUILD_DIR" -name '*.gcda' -delete
ctest --test-dir "$BUILD_DIR" --output-on-failure --timeout 300 -R "$CTEST_REGEX"

echo "== install gcovr =="
python3 -m pip install -q 'gcovr>=7'

FILTER_ARGS=()
for g in "${FOCUS_FILTERS[@]}"; do
  FILTER_ARGS+=(--filter "$g")
done

SUMMARY_JSON="$OUT/focus_coverage.json"
SUMMARY_TXT="$OUT/focus_coverage.txt"
GATE_JSON="$OUT/focus_gate.json"

echo "== gcovr summary =="
python3 -m gcovr \
  --root engine/solver \
  --object-directory "$BUILD_DIR" \
  --exclude-unreachable-branches \
  --exclude-throw-branches \
  "${FILTER_ARGS[@]}" \
  --json-pretty \
  --json "$SUMMARY_JSON" \
  --txt "$SUMMARY_TXT" \
  --print-summary

python3 - "$SUMMARY_JSON" "$GATE_JSON" <<'PY'
"""Gate: every focused source file must appear with line coverage > 0%."""
from __future__ import annotations

import json
import sys
from pathlib import Path

summary_path = Path(sys.argv[1])
gate_path = Path(sys.argv[2])
data = json.loads(summary_path.read_text(encoding="utf-8"))
files = data.get("files") or []

required = {
    "pressure_solver_fallback.cpp",
    "pressure_solver_fallback_partition.cpp",
    "pressure_solver_fallback_mutation.cpp",
    "pressure_solver_fallback_aggregate.cpp",
    "pressure_solver_fallback_full.cpp",
    "pressure_solver_fallback_decision.cpp",
    "aircon_capacity.cpp",
    "thermal_direct_solve.cpp",
}


def file_stats(entry: dict) -> dict:
    path = str(entry.get("file") or "")
    detail = entry.get("lines") or []
    line_total = 0
    line_covered = 0
    branch_total = 0
    branch_covered = 0
    for line in detail:
        if line.get("gcovr/noncode"):
            continue
        line_total += 1
        if int(line.get("count") or 0) > 0:
            line_covered += 1
        for br in line.get("branches") or []:
            branch_total += 1
            if int(br.get("count") or 0) > 0:
                branch_covered += 1
    pct = (100.0 * line_covered / line_total) if line_total else 0.0
    return {
        "file": path,
        "line_covered": line_covered,
        "line_total": line_total,
        "line_percent": round(pct, 2),
        "branch_covered": branch_covered,
        "branch_total": branch_total,
        "branch_percent": round((100.0 * branch_covered / branch_total), 2) if branch_total else 0.0,
    }


by_base: dict[str, dict] = {}
for entry in files:
    path = str(entry.get("file") or "")
    base = Path(path).name
    if base.endswith(".h"):
        continue
    by_base[base] = file_stats(entry)

missing = sorted(required - set(by_base))
uncovered = sorted(
    b for b, info in by_base.items() if b in required and info["line_covered"] <= 0
)
gate = {
    "schema_version": 1,
    "required_files": sorted(required),
    "files": {b: by_base[b] for b in sorted(by_base) if b in required},
    "missing": missing,
    "uncovered": uncovered,
    "ok": not missing and not uncovered,
}
gate_path.write_text(json.dumps(gate, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
print(json.dumps(gate, indent=2, ensure_ascii=False))
if not gate["ok"]:
    sys.exit(1)
print("focus coverage gate: OK")
PY

echo "wrote $SUMMARY_JSON"
echo "wrote $GATE_JSON"
echo "wrote $SUMMARY_TXT"
