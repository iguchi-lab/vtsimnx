"""Run RAC vs CRIEPI on the standard-house AC4 case with uniform room-AC catalog specs."""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOLS = ROOT / "engine" / "tools"
sys.path[:0] = [str(TOOLS), str(ROOT), str(ROOT / "engine")]

from app.builder import build_config  # noqa: E402
from app import solver_runner as sr  # noqa: E402

from rac_criepi_standard_house import (  # noqa: E402
    SOURCE,
    comparison_delta,
    configure_uniform_room_ac,
    empty_report,
    find_extreme_weeks,
    iter_tatami_sizes,
    load_standard_house_source,
    outdoor_temperature_series,
    summarize_artifact,
    truncate_raw,
    validate_report_schema,
)


def _run_case(
    built: dict,
    *,
    run_id: str,
    tatami: int,
    model: str,
    raw_for_metrics: dict,
) -> dict:
    start = time.perf_counter()
    out = sr.run_solver(built, run_id=run_id)
    row: dict = {
        "model": model.upper(),
        "tatami": tatami,
        "seconds": time.perf_counter() - start,
        "status": out.get("status"),
        "error": out.get("error"),
    }
    if out.get("status") != "ok":
        row["metrics"] = None
        return row

    art = sr.resolve_artifact_path(out["artifact_dir"])
    row["metrics"] = summarize_artifact(art, out, raw_for_metrics)
    row["artifact_dir"] = str(out.get("artifact_dir"))
    row["solve_timesteps"] = out.get("metrics", {}).get("solve_timesteps")
    return row


def _attach_ac_spec(row: dict, raw: dict) -> None:
    row["ac_spec"] = raw["aircon"][0]["ac_spec"]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--hours", type=int, default=8760)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="CI-friendly smoke run (168 h from 1 Jan; extreme-week indices still from full climate in source)",
    )
    parser.add_argument("--tatami", type=int, nargs="+", default=list(iter_tatami_sizes(None)))
    parser.add_argument(
        "--extreme-week-metrics",
        action="store_true",
        help="After the main period, add metrics slices for coldest/hottest weeks (full-year source only)",
    )
    args = parser.parse_args()

    hours = 168 if args.quick else args.hours
    if not 1 <= hours <= 8760:
        parser.error("hours must be between 1 and 8760")

    args.output.mkdir(parents=True, exist_ok=True)
    full_raw = load_standard_house_source(args.source)
    climate = outdoor_temperature_series(full_raw)
    extreme_weeks = find_extreme_weeks(climate)

    report = empty_report(hours=hours, quick=bool(args.quick), extreme_weeks=extreme_weeks)
    report["source_sha256"] = hashlib.sha256(args.source.read_bytes()).hexdigest()
    report["solver_sha256"] = hashlib.sha256(args.solver.read_bytes()).hexdigest()

    sr.SOLVER_EXE = args.solver.resolve()
    sr.BASE_DIR = args.output.resolve()
    os.environ.setdefault("VTSIMNX_TIMINGS", "1")

    raw_period = truncate_raw(full_raw, hours)
    slices: list[tuple[str, dict, slice | None]] = [("main", raw_period, None)]
    if args.extreme_week_metrics and not args.quick and hours == 8760:
        for label, window in extreme_weeks.items():
            start = int(window["start_hour"])
            week = int(window["hours"])
            slices.append(
                (
                    f"week_{label}",
                    truncate_raw(full_raw, week, start_hour=start),
                    None,
                )
            )

    ok = True
    for tatami in iter_tatami_sizes(args.tatami):
        comparison: dict = {"tatami": tatami, "rac": {}, "criepi": {}, "delta": {}, "periods": {}}
        for period_name, period_raw, _ in slices:
            period_entry: dict = {}
            for model in ("RAC", "CRIEPI"):
                configured = configure_uniform_room_ac(period_raw, tatami, model)
                built = build_config(configured, output_path=None)
                built["simulation"].setdefault("log", {})["verbosity"] = 0
                run_id = f"rac_criepi_{tatami}tatami_{model.lower()}_{period_name}"
                run_row = _run_case(
                    built,
                    run_id=run_id,
                    tatami=tatami,
                    model=model,
                    raw_for_metrics=configured,
                )
                _attach_ac_spec(run_row, configured)
                period_entry[model.lower()] = run_row
                ok = ok and run_row.get("status") == "ok"
            if period_entry["rac"].get("metrics") and period_entry["criepi"].get("metrics"):
                period_entry["delta"] = comparison_delta(period_entry["rac"], period_entry["criepi"])
            comparison["periods"][period_name] = period_entry

        comparison["rac"] = comparison["periods"]["main"]["rac"]
        comparison["criepi"] = comparison["periods"]["main"]["criepi"]
        comparison["delta"] = comparison["periods"]["main"].get("delta", {})
        report["comparisons"].append(comparison)

        out_path = args.output / f"summary_{tatami}tatami.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps({"tatami": tatami, "periods": list(comparison["periods"])}), flush=True)

    summary_path = args.output / "summary.json"
    summary_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    validate_report_schema(report)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())