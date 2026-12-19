"""Compare two solvers with identical Tokyo 2025 inputs and retain audits only.

Use the weather files described in docs/records/tokyo_annual_2025.md.
Run python -m scripts.paired_tokyo BASE HEAD --grade 4 with engine on PYTHONPATH.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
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


def compare(reference, candidate, grade, output):
    from .verify_tokyo_matrix import prepare, tokyo_annual

    weather = tokyo_annual.weather()
    output.mkdir(exist_ok=False)
    binaries = {k: digest(p) for k, p in (("base", reference), ("head", candidate))}
    for index, scale in enumerate((8, 0, 4, 1, 2, .5)):
        for offset, system in enumerate(("05p", "ac4")):
            name = f"{system}-{grade}-{scale}"
            model = prepare(weather, system, grade, scale)
            model["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
            data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode()
            row = {"case": name, "input": hashlib.sha256(data).hexdigest(), "binaries": binaries}
            order = [("base", reference), ("head", candidate)]
            if (index + offset) % 2:
                order.reverse()
            for key, exe in order:
                row[key] = solve(exe, model, data)
            a, b = row["base"]["files"], row["head"]["files"]
            row["changed"] = sorted(k for k in a.keys() | b.keys() if a.get(k) != b.get(k))
            (output / (name + ".json")).write_text(
                json.dumps(row, ensure_ascii=False, allow_nan=False, indent=1), encoding="utf8")
            summary = {"case": name, "changed": len(row["changed"])}
            for key in ("base", "head"):
                audit = row[key]["audit"]
                summary[key] = dict(seconds=round(row[key]["seconds"], 3), unmet=audit["unmet"],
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
    parser.add_argument("--output", type=Path, default=Path("paired-results"))
    args = parser.parse_args()
    if not args.verify_weather and not (args.base and args.head and args.grade):
        parser.error("Provide BASE HEAD --grade N or --verify-weather")
    verify_weather()
    if not args.verify_weather:
        compare(args.base.resolve(strict=True), args.head.resolve(strict=True), args.grade, args.output)


if __name__ == "__main__":
    main()
