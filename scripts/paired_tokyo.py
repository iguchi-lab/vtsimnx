"""Compare two solvers with identical Tokyo 2025 inputs and retain audits only.

Use the weather files described in docs/records/tokyo_annual_2025.md.
Run python -m scripts.paired_tokyo BASE HEAD --grade 4 with engine on PYTHONPATH.
"""
import argparse
import hashlib
import json
import os
import re
import shutil
from pathlib import Path
import statistics
import subprocess
import tempfile
import time


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def verify_weather():
    for path, expected in (
        ("2024.gz", "949d2627a0ab2efe57cdf2bbb624724bebe5d9d9a13b42350bfb93c9ed4d0578"),
        ("2025.gz", "5194371285fe7901a056330289e534429660e22c953ba6ab86e2d0f5b8f4b914"),
    ):
        if digest(Path(path)) != expected:
            raise ValueError(f"Weather file changed: {path}")
    era = json.loads(Path("solar25.json").read_bytes())
    data = json.dumps(era["hourly"], sort_keys=True).encode()
    if hashlib.sha256(data).hexdigest() != "bd90961a1cccd6ab4f0bdb6a162c9a5003435784cac28244b9a2b4dcafe71a20":
        raise ValueError("ERA5 hourly data changed")


def parse_allocations(stderr):
    """glibc libmemusage counters; not RSS or live heap size."""
    report = re.sub(r"\x1b\[[0-9;]*m", "", stderr)
    heap = re.search(r"heap total: (\d+), heap peak: (\d+)", report)
    rows = re.findall(r"^\s*(malloc|realloc|calloc)\|\s*(\d+)\s+(\d+)\s+(\d+)", report, re.M)
    if heap is None or {row[0] for row in rows} != {"malloc", "realloc", "calloc"}:
        raise ValueError("Missing glibc libmemusage allocation counters")
    return {
        "heap_total_bytes": int(heap[1]), "heap_peak_bytes": int(heap[2]),
        "calls": sum(int(row[1]) for row in rows),
        "reported_bytes": sum(int(row[2]) for row in rows),
        "failed_calls": sum(int(row[3]) for row in rows),
        "by_function": {row[0]: dict(calls=int(row[1]), bytes=int(row[2]), failures=int(row[3])) for row in rows},
    }


def pressure_counts(metrics, *, require_no_ceres=False):
    """Older baselines do not report dispatches; iterations cannot substitute."""
    names = ("pressure_solve_calls", "pressure_ceres_calls", "pressure_ceres_refinement",
             "pressure_ceres_after_newton", "pressure_ceres_other")
    if not any(name in metrics for name in names[1:]):
        if metrics.get("pressure_solver") == "native":
            solves = metrics.get("pressure_solve_calls")
            if type(solves) is not int or solves < 0:
                raise ValueError("Invalid pressure solve count")
            return {"pressure_solve_calls": solves}
        if require_no_ceres:
            raise ValueError("Candidate lacks Ceres call counts")
        return None
    counts = {name: metrics.get(name) for name in names}
    if any(type(value) is not int or value < 0 for value in counts.values()):
        raise ValueError(f"Invalid pressure counters: {counts}")
    calls = counts["pressure_ceres_calls"]
    solves = sum(counts[name] for name in names[2:])
    if bool(calls) != bool(solves) or solves > min(calls, counts["pressure_solve_calls"]):
        raise ValueError(f"Inconsistent pressure counters: {counts}")
    if require_no_ceres and calls:
        raise ValueError(f"Candidate used Ceres: {counts}")
    return counts


def solve(exe, model, data, *, profile=False, memusage=None, require_no_ceres=False):
    from .verify_tokyo_matrix import audit

    env = {k: v for k, v in os.environ.items() if not k.startswith("VTSIMNX_")}
    if profile:
        env["VTSIMNX_DATA_PROFILE"] = "1"
    if memusage:
        # Do not include instrumented timings in ordinary comparisons. Preload
        # only into the solver, never into the GNU time process.
        env["LD_PRELOAD"] = str(memusage)
        env["MEMUSAGE_NO_TIMER"] = "1"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "input.json").write_bytes(data)
        command = [exe, "input.json", "out.json"]
        time_exe = shutil.which("time")
        if time_exe and not memusage:
            command = [time_exe, "-f", "%M", "-o", "rss.txt", "--", *command]
        start = time.monotonic()
        process = subprocess.run(command, cwd=root, env=env, check=True, timeout=1800,
                                 stdout=subprocess.DEVNULL,
                                 stderr=subprocess.PIPE if memusage else None)
        seconds = time.monotonic() - start
        out = root / "out.json"
        meta = json.loads(out.read_bytes())
        if meta.get("status") != "ok":
            raise RuntimeError(meta.get("error", "solver failed"))
        pressure = pressure_counts(meta["metrics"], require_no_ceres=require_no_ceres)
        artifacts = root / meta["artifact_dir"]
        result = audit(model, out)
        series = list(artifacts.glob("*.bin"))
        files = {p.name: digest(p) for p in series}
        if not files:
            raise ValueError("No result series")
        files["schema.json"] = digest(artifacts / "schema.json")
        timing = {t["name"]: t["duration_ms"] for t in meta["timings"] if not t.get("meta")}
        phases = {k.removeprefix("data_profile_"): v for k, v in timing.items()
                  if k.startswith("data_profile_")}
        if profile:
            if not phases or min(phases.values()) < 0:
                raise ValueError("Missing or negative exclusive phase timing")
            total = timing["simulation_total"]
            partition = sum(v for k, v in phases.items() if k != "close_files")
            if abs(total - partition) > max(1, total * .001):
                raise ValueError(f"Phase timing does not partition simulation_total: {partition} vs {total}")
        elif phases:
            raise ValueError("Unexpected data profiling in ordinary run")
        rss = root / "rss.txt"
        summary = {"pressure": pressure, "seconds": seconds, "files": files, "audit": result,
                   "peak_rss_kib": int(rss.read_text().strip()) if rss.exists() else None,
                   "series_bytes": sum(p.stat().st_size for p in series),
                   "artifact_bytes": out.stat().st_size + sum(p.stat().st_size for p in artifacts.iterdir()
                                                              if p.is_file()),
                   "timing_ms": timing,
                   "solver_phase_ms": {k: meta["metrics"][k] for k in
                                       ("pressure_ms", "thermal_ms", "humidity_ms", "aircon_ms")}}
        if memusage:
            summary["allocations"] = parse_allocations(process.stderr.decode(errors="replace"))
        if profile:
            summary["data_phase_ms"] = phases
        return summary


def compare(reference, candidate, grade, output, *, sensible=False, repeat=1, gap=None, reverse=False,
            profile_head=False, memusage=None, require_identical=False, require_no_ceres=False):
    from .verify_tokyo_matrix import prepare, tokyo_annual

    weather = tokyo_annual.weather()
    output.mkdir(parents=True, exist_ok=False)
    binaries = {k: digest(p) for k, p in (("base", reference), ("head", candidate))}
    scales = (8, 0, 4, 1, 2, .5) if gap is None else (gap,)
    for index, scale in enumerate(scales):
        for offset, system in enumerate(("05p", "ac4")):
            name = f"{system}-{grade}-{scale:g}"
            model = prepare(weather, system, grade, scale)
            if not sensible:
                model["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
            data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode()
            row = {"case": name, "input": hashlib.sha256(data).hexdigest(),
                   "binaries": binaries, "method": "sensible" if sensible else "enthalpy"}
            order = [("base", reference), ("head", candidate)]
            if (index + offset + int(reverse)) % 2:
                order.reverse()
            row["first"] = order[0][0]
            times = {"base": [], "head": []}
            row["measurements"] = {"base": [], "head": []}
            for attempt in range(repeat):
                for key, exe in order:
                    measurement = solve(exe, model, data, require_no_ceres=require_no_ceres and key == "head")
                    times[key].append(measurement["seconds"])
                    row["measurements"][key].append({k: v for k, v in measurement.items()
                                                     if k not in ("audit", "files")})
                    if attempt and measurement["files"] != row[key]["files"]:
                        raise ValueError(f"Non-reproducible time series: {name} {key}")
                    row[key] = measurement
                order.reverse()
            row["timings"] = times
            a, b = row["base"]["files"], row["head"]["files"]
            row["changed"] = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            if profile_head:
                row["profile_head"] = []
                for _ in range(repeat):
                    measurement = solve(candidate, model, data, profile=True, require_no_ceres=require_no_ceres)
                    if measurement["files"] != b or measurement["peak_rss_kib"] is None:
                        raise ValueError(f"Profile output mismatch or missing GNU time RSS: {name}")
                    row["profile_head"].append({k: v for k, v in measurement.items()
                                                 if k not in ("audit", "files")})
            if memusage:
                row["allocations"] = {}
                for key, exe in order:
                    measurement = solve(exe, model, data, memusage=memusage,
                                        require_no_ceres=require_no_ceres and key == "head")
                    if measurement["files"] != row[key]["files"]:
                        raise ValueError(f"Allocation profiling changed time series: {name} {key}")
                    row["allocations"][key] = measurement["allocations"]
            (output / (name + ".json")).write_text(
                json.dumps(row, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
            summary = {"case": name, "changed": len(row["changed"]), "method": row["method"],
                       "timings": {k: [round(t, 3) for t in series] for k, series in times.items()}}
            for key in ("base", "head"):
                audit = row[key]["audit"]
                units = list(audit["operation_by_unit"].values())
                summary[key] = dict(seconds=round(statistics.median(times[key]), 3), unmet=audit["unmet"],
                                    idle=sum(len(u["unmet_zero_power_and_load"]) for u in units),
                                    power_only=sum(len(u["unmet_power_only"]) for u in units),
                                    loaded=sum(len(u["unmet_with_load"]) for u in units),
                                    starts=sum(u["load_starts"] for u in units),
                                    stops=sum(u["load_stops"] for u in units),
                                    sensible=sum(u["sensible_kWh"] for u in units),
                                    latent=sum(u["latent_kWh"] for u in units),
                                    peak=audit["peak_unmet"], balances=audit["balances"],
                                    supersat=audit["supersat"], air_excess=audit["air_excess"],
                                    power=sum(v["power_kWh"] for v in audit["hvac"]["equipment"].values()),
                                    over=sum(v[mode]["above_rating_plus_1mW_h"]
                                             for v in audit["hvac"]["equipment"].values()
                                             for mode in ("heating", "cooling")),
                                    **audit["control_counts_with_warmup"])
            summary["pressure"] = {k: row[k]["pressure"] for k in ("base", "head")}
            print("PAIRED", json.dumps(summary, allow_nan=False), flush=True)
            if profile_head:
                print("DATA_PROFILE", json.dumps({
                    "case": name, "method": row["method"],
                    "ordinary_seconds": {k: statistics.median(v) for k, v in times.items()},
                    "peak_rss_kib": {k: statistics.median(x["peak_rss_kib"] for x in measurements)
                                     for k, measurements in row["measurements"].items()},
                    "series_bytes": row["head"]["series_bytes"],
                    "profile_seconds": statistics.median(x["seconds"] for x in row["profile_head"]),
                    "phase_ms": {k: statistics.median(x["data_phase_ms"][k] for x in row["profile_head"])
                                 for k in row["profile_head"][0]["data_phase_ms"]},
                    "allocations": row.get("allocations"),
                }, allow_nan=False), flush=True)
            if require_identical and row["changed"]:
                raise ValueError(f"Output changed: {name} {row['changed']}")
            if any(summary["head"][k] for k in ("over", "air_excess", "supersat")):
                raise ValueError(f"Physical check failed: {name}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify-weather", action="store_true")
    parser.add_argument("base", type=Path, nargs="?")
    parser.add_argument("head", type=Path, nargs="?")
    parser.add_argument("--grade", type=int, choices=range(4, 8))
    parser.add_argument("--reverse", action="store_true", help="Reverse the initial solver order for every pair")
    parser.add_argument("--sensible", action="store_true", help="Use the default sensible heat method")
    parser.add_argument("--gap", type=float, choices=(0, .5, 1, 2, 4, 8), help="Restrict to one gap scale")
    parser.add_argument("--repeat", type=int, default=1, help="Alternating run pairs per case")
    parser.add_argument("--profile-head", action="store_true", help="Separate repeated detailed phase measurements")
    parser.add_argument("--memusage", type=Path, help="Separate allocation pass using glibc libmemusage.so")
    parser.add_argument("--require-no-ceres", action="store_true",
                        help="Require measured zero pressure Ceres calls for every candidate run")
    parser.add_argument("--require-identical", action="store_true", help="Fail on any schema or series difference")
    parser.add_argument("--output", type=Path, default=Path("paired-results"))
    args = parser.parse_args()
    if not args.verify_weather and not (args.base and args.head and args.grade):
        parser.error("Provide BASE HEAD --grade N or --verify-weather")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    verify_weather()
    if not args.verify_weather:
        compare(args.base.resolve(strict=True), args.head.resolve(strict=True), args.grade, args.output,
                sensible=args.sensible, repeat=args.repeat, gap=args.gap, reverse=args.reverse,
                profile_head=args.profile_head, memusage=args.memusage.resolve(strict=True) if args.memusage else None,
                require_identical=args.require_identical, require_no_ceres=args.require_no_ceres)


if __name__ == "__main__":
    main()
