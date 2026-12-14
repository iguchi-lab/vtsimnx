"""標準住宅の年間入力で、全 JSON と float64 系列（Issue #203）の入力コストを比べる。

- Python: write_input_json の書き出し時間（3 回の最小）とファイルサイズ
- ソルバ: 両形式で年間計算し、timings と成果物（result_files）のバイト一致を確認

使い方:
    PYTHONPATH=<repo> python3 engine/tools/measure_input_series.py --out docs/records/validation/solver_input_binary_series_2026-12-14.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ENGINE = Path(__file__).resolve().parents[1]
for p in (ENGINE, ENGINE / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from app.builder import build_config  # noqa: E402
from app.solver_input_cache import sha256_file, write_input_json  # noqa: E402
from app.solver_input_series import series_path_for, split_input_series  # noqa: E402
from rac_criepi_standard_house import load_standard_house_source  # noqa: E402

MODES = ("json", "binary")


def _git_head() -> str:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=ENGINE, capture_output=True, text=True, check=True
        ).stdout.strip()
    except Exception:
        return ""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--solver", type=Path, default=ENGINE / "build" / "vtsimnx_solver")
    parser.add_argument("--repeat", type=int, default=3)
    parser.add_argument("--no-solve", action="store_true", help="Python 側の書き出しだけ測る")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    built = build_config(load_standard_house_source(), output_path=None)
    built["simulation"].setdefault("log", {})["verbosity"] = 0
    work = Path(tempfile.mkdtemp(prefix="vtsimnx_input_series_"))

    split = split_input_series(built)
    report: dict = {
        "commit": _git_head(),
        "input": "standard house (rac_criepi_standard_house.load_standard_house_source)",
        "length": built["simulation"]["index"]["length"],
        "split": {"arrays": split.n_arrays, "values": split.n_values, "replaced": split.n_replaced},
        "modes": {},
    }
    del split

    for mode in MODES:
        path = work / f"input_{mode}.json"
        best = float("inf")
        for _ in range(args.repeat):
            t0 = time.perf_counter()
            write_input_json(
                built, path=path, pretty=False, sort_keys=False, binary_series=mode == "binary"
            )
            best = min(best, time.perf_counter() - t0)
        series = series_path_for(path)
        report["modes"][mode] = {
            "python_write_s": round(best, 3),
            "json_bytes": path.stat().st_size,
            "series_bytes": series.stat().st_size if series.exists() else 0,
            "json_sha256": sha256_file(path),
        }

    if not args.no_solve:
        report["solver_sha256"] = sha256_file(args.solver)
        artifacts = {}
        for mode in MODES:
            run = work / f"run_{mode}"
            run.mkdir()
            t0 = time.perf_counter()
            subprocess.run(
                [str(args.solver), str(work / f"input_{mode}.json"), str(run / "out.json")],
                cwd=run, check=False, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
            )
            wall = time.perf_counter() - t0
            out = json.loads((run / "out.json").read_text(encoding="utf-8"))
            files = out.get("result_files") or {}
            names = list(files.values()) if isinstance(files, dict) else list(files)
            artifacts[mode] = (run / out.get("artifact_dir", ""), names)
            report["modes"][mode].update(
                {
                    "status": out.get("status"),
                    "solver_wall_s": round(wall, 2),
                    "timings_ms": {
                        t["name"]: round(float(t.get("duration_ms", 0.0)), 1) for t in out.get("timings", [])
                    },
                }
            )
        (dir_a, names), (dir_b, _) = artifacts["json"], artifacts["binary"]
        digests = {n: hashlib.sha256((dir_a / n).read_bytes()).hexdigest() for n in names}
        report["artifacts"] = {
            "files": len(names),
            "identical": all(
                hashlib.sha256((dir_b / n).read_bytes()).hexdigest() == d for n, d in digests.items()
            ),
        }

    text = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
