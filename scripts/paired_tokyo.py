"""Compare two solvers with identical Tokyo 2025 inputs and retain audits only.

Use the weather files described in docs/records/tokyo_annual_2025.md.
Run python -m scripts.paired_tokyo BASE HEAD --grade 4 with engine on PYTHONPATH.
"""
import argparse
import hashlib
import json
import os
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


def solve(exe, model, data):
    from .verify_tokyo_matrix import audit

    env = {k: v for k, v in os.environ.items() if not k.startswith("VTSIMNX_")}
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        (root / "input.json").write_bytes(data)
        start = time.monotonic()
        subprocess.run([exe, "input.json", "out.json"], cwd=root, env=env,
                       check=True, timeout=1800, stdout=subprocess.DEVNULL)
        seconds = time.monotonic() - start
        out = root / "out.json"
        meta = json.loads(out.read_bytes())
        if meta.get("status") != "ok":
            raise RuntimeError(meta.get("error", "solver failed"))
        result = audit(model, out)
        files = {p.name: digest(p) for p in (root / meta["artifact_dir"]).glob("*.bin")}
        if not files:
            raise ValueError("No result series")
        return {"seconds": seconds, "files": files, "audit": result}


def compare(reference, candidate, grade, output, *, sensible=False, repeat=1, gap=None, reverse=False):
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
            for attempt in range(repeat):
                for key, exe in order:
                    measurement = solve(exe, model, data)
                    times[key].append(measurement["seconds"])
                    if attempt and measurement["files"] != row[key]["files"]:
                        raise ValueError(f"Non-reproducible time series: {name} {key}")
                    row[key] = measurement
                order.reverse()
            row["timings"] = times
            a, b = row["base"]["files"], row["head"]["files"]
            row["changed"] = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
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
            print("PAIRED", json.dumps(summary, allow_nan=False), flush=True)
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
    parser.add_argument("--output", type=Path, default=Path("paired-results"))
    args = parser.parse_args()
    if not args.verify_weather and not (args.base and args.head and args.grade):
        parser.error("Provide BASE HEAD --grade N or --verify-weather")
    if args.repeat < 1:
        parser.error("--repeat must be positive")
    verify_weather()
    if not args.verify_weather:
        compare(args.base.resolve(strict=True), args.head.resolve(strict=True), args.grade, args.output,
                sensible=args.sensible, repeat=args.repeat, gap=args.gap, reverse=args.reverse)


if __name__ == "__main__":
    main()
