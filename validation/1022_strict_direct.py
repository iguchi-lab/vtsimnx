"""Strict direct-temperature control: reject the actual legacy call, not just final classification."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path

p = importlib.import_module("validation.1022_probe")


def cases(group):
    if group.startswith("humidity-"):
        yield from p.humidity_annual_cases(int(group.split("-")[1]), "enthalpy")
    elif group == "rh95":
        for name, model, kind in p.tokyo_cases(4,"enthalpy"):
            if name == "auto-4-enthalpy-ac4-std":
                yield name, model, kind
    elif group.startswith("reheat-"):
        rh = group.split("-")[1]
        for name, model, kind in p.synthetic_cases("duct"):
            if name.endswith("-"+rh):
                yield name, model, kind
    elif group.startswith(("tokyo-", "duct-")):
        _, grade, transport = group.split("-")
        for name, model, kind in p.tokyo_cases(int(grade), transport):
            if kind in ("auto", "fixed") and name.endswith(("-05p-std",) if group.startswith("duct-") else ("-ac4-std", "-ac4-bf", "-ac4-coil_aoaf")):
                yield name, model, kind
    else:
        fixed = int(group.split("-")[1])
        name = f"synthetic-ac4-{fixed}-1-60"
        _, model, kind = next(row for row in p.synthetic_cases("ac4") if row[0] == name)
        for method in ("rh95", "bf", "coil_aoaf"):
            for unit in model["nodes"]:
                if unit["type"] != "aircon":
                    continue
                unit["control_mode"] = "temperature_priority"
                unit["ac_spec"]["latent_method"] = method
                if method == "coil_aoaf":
                    unit["ac_spec"]["Ao"] = 2.
            yield f"fixedtx-{fixed}-{method}", model, kind


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--group", required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    reports = []
    for name, model, kind in cases(args.group):
        data = p.dump(model)
        previous = args.reports / "before"
        previous.mkdir(exist_ok=True)
        old = p.run(args.before.resolve(strict=True), data, model, kind, "strict", name, previous)
        row = p.run(args.solver.resolve(strict=True), data, model, kind, "strict", name, args.reports)
        second = p.run(args.solver.resolve(strict=True), data, model, kind, "strict", name, args.reports)
        last = p.run(args.before.resolve(strict=True), data, model, kind, "strict", name, previous)
        for check in (second, last):
            assert all(check[k] == old[k] for k in ("status","series","metrics","audit","legacy_calls"))
        row["times_abba"] = [r["loop_s"] for r in (old, row, second, last)]
        row["before_s"] = old.get("loop_s")
        row["differences"] = [field for field in ("status", "series", "metrics", "audit", "legacy_calls")
                              if old.get(field) != row.get(field)]
        if row["differences"]:
            (previous / (name + ".json")).write_text(json.dumps(old))
        print("PAIR", name, row["differences"], row["before_s"], row.get("loop_s"), flush=True)
        reports.append(dict(case=name, input_sha256=hashlib.sha256(data).hexdigest(), **row))
        (args.reports / "strict.json").write_text(json.dumps(reports, indent=2, ensure_ascii=False))
        print(name, row.get("status"), row.get("legacy_calls"), row.get("first_legacy"), row.get("error"), row.get("audit"), flush=True)
    assert len(reports) == (1 if args.group=="rh95" else 2 if args.group.startswith("humidity-") else (2 if args.group.startswith("duct-") else 6 if args.group.startswith("tokyo-") else 4 if args.group == "reheat-60" else 2 if args.group.startswith("reheat-") else 3))
    assert all(not row["differences"] and row["status"] == "ok" and row["legacy_calls"] == 0 and
               row["metrics"]["hvac_final"]["final_sequential"] == 0 and
               row["audit"]["passed"] for row in reports), "Strict legacy-entry prohibition or physical audit failed"


if __name__ == "__main__":
    main()
