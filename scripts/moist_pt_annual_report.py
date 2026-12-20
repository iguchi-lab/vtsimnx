"""Summarize #418 annual comparison artifacts, without hiding failures."""
import argparse
from collections import Counter
from pathlib import Path
import json
import statistics


def summarize(rows):
    result = {"count": len(rows), "cases": sorted(r["case"] for r in rows)}
    timings = [r["median_seconds"] for r in rows]
    ratios = [t["head"]/t["base"] for t in timings]
    result["timing"] = {
        "sum_seconds": {k: sum(t[k] for t in timings) for k in ("base", "head")},
        "median_percent_change": 100*(statistics.median(ratios)-1),
        "fastest_percent_change": 100*(min(ratios)-1),
        "slowest_percent_change": 100*(max(ratios)-1),
        "faster_cases": sum(v<1 for v in ratios),
        "slower_cases": sum(v>1 for v in ratios),
    }
    trials = Counter()
    for row in rows:
        trials.update(row["trial_profile"])
    result["trials"] = dict(trials)
    result["no_adoption_cases"] = [r["case"] for r in rows
                                    if not r["trial_profile"].get("accepted")]
    result["counts"] = {m: {k: sum(r["counts"][m][k] for r in rows)
                            for k in rows[0]["counts"][m]}
                        for m in ("base", "head")}
    result["max_differences"] = {}
    for field in ("thermal_temperature", "humidity_x", "vent_pressure", "vent_flow_rate",
                  "aircon_sensible_heat", "aircon_latent_heat", "aircon_power", "aircon_room_rh"):
        entries = [(r["case"], r["differences"][field]) for r in rows
                   if field in r["differences"]]
        if not entries:
            continue
        case, val = max(entries, key=lambda p: p[1]["max_abs"])
        item = {"max_abs": val["max_abs"], "case": case, "key": val["max_key"],
                "evaluation_hour": val["evaluation_hour"]}
        if "room_max_abs" in val:
            room_case, room = max(entries, key=lambda p: p[1]["room_max_abs"])
            item.update(room_max_abs=room["room_max_abs"], room_case=room_case)
        if "annual_total_base_kWh" in val:
            item["max_annual_kWh_difference"] = max(
                abs(v["annual_total_head_kWh"]-v["annual_total_base_kWh"]) for _, v in entries)
        result["max_differences"][field] = item

    def excess(r, mode):
        return sum(v[m]["above_rating_plus_1mW_h"]
                   for v in r["audits"][mode]["hvac"]["equipment"].values()
                   for m in ("heating", "cooling"))

    result["physical"] = {
        mode: {"over": sum(excess(r, mode) for r in rows),
               "supersat": sum(r["audits"][mode]["supersat"] for r in rows),
               "air_excess": sum(r["audits"][mode]["air_excess"] for r in rows),
               "max_balance": [max(r["audits"][mode]["balances"][i] for r in rows)
                                for i in range(len(rows[0]["audits"][mode]["balances"]))],
               "unmet": sum(r["audits"][mode]["unmet"] for r in rows),
               "peak_unmet": max(r["audits"][mode]["peak_unmet"] for r in rows)}
        for mode in ("base", "head")
    }
    result["changed_unmet_cases"] = [
        {"case": r["case"], "base": r["audits"]["base"]["unmet"],
         "head": r["audits"]["head"]["unmet"]}
        for r in rows if r["audits"]["base"]["unmet"] != r["audits"]["head"]["unmet"]
    ]
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", nargs="+", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--system", choices=("ac4", "05p", "both"), default="both")
    args = p.parse_args()
    rows = {}
    for root in args.results:
        paths = root.rglob("*.json") if root.is_dir() else [root]
        for path in paths:
            row = json.loads(path.read_text())
            if "case" not in row or "median_seconds" not in row:
                continue
            case = row["case"]
            if case in rows:
                raise ValueError(f"Duplicate result: {case}")
            rows[case] = row
    systems = ("ac4", "05p") if args.system == "both" else (args.system,)
    expected = {f"{system}-{grade}-{gap:g}" for system in systems
                for grade in range(4, 8) for gap in (0,.5,1,2,4,8)}
    missing = sorted(expected - rows.keys())
    unexpected = sorted(rows.keys() - expected)
    report = {"expected": len(expected), "actual": len(rows), "missing": missing,
              "unexpected": unexpected, "systems": {}}
    for system in systems:
        selected = [r for case, r in rows.items() if case.startswith(system+"-")]
        if selected:
            report["systems"][system] = summarize(selected)
    if rows:
        report["combined"] = summarize(list(rows.values()))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if missing or unexpected:
        raise SystemExit("Incomplete or unexpected cases; not suitable for adoption decision")
    if any(report["combined"]["physical"]["head"][k] for k in ("over","supersat","air_excess")):
        raise SystemExit("Physical checks failed")


if __name__ == "__main__":
    main()
