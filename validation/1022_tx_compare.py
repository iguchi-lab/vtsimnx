"""Compare the reduced T/X trial to the release on pressure-disabled RAC."""
import argparse
import hashlib
import importlib
import json
from pathlib import Path
import tempfile

probe = importlib.import_module("validation.1022_probe")
compare = importlib.import_module("validation.1022_retry_compare")

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--rh", type=int, required=True)
    parser.add_argument("--fixed", type=int, choices=(0, 1), required=True)
    parser.add_argument("--method", choices=("humidity", "rh95", "bf", "coil_aoaf", "humidity_bf", "humidity_coil_aoaf"), required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    name, model, kind = next(row for row in probe.synthetic_cases("ac4") if row[0] == f"synthetic-ac4-{args.fixed}-1-{args.rh}")
    assert not model["simulation"]["calc_flag"]["p"]
    if args.method != "humidity":
        for unit in model["nodes"]:
            if unit["type"] == "aircon":
                priority, method = ("humidity_priority", args.method.removeprefix("humidity_")) if args.method.startswith("humidity_") else ("temperature_priority", args.method)
                unit["control_mode"] = priority
                unit["ac_spec"]["latent_method"] = method
                if method == "coil_aoaf":
                    unit["ac_spec"]["Ao"] = 2.0
    name = f"tx-{args.fixed}-{args.rh}-{args.method}"
    data = probe.dump(model)
    result = {"case": name, "input_sha256": hashlib.sha256(data).hexdigest(),
              "steps": model["simulation"]["index"]["length"]}
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for label, mode, exe in (("baseline", "trace", args.baseline),
                                  ("candidate", "trace", args.candidate),
                                  ("strict", "strict", args.candidate)):
            d = args.reports / label
            d.mkdir(exist_ok=True)
            result[label] = probe.run(exe.resolve(strict=True), data, model, kind, mode, name, d, temp / label)
            print(label, result[label]["status"], result[label].get("legacy_calls"),
                  result[label].get("error"), result[label].get("audit"), flush=True)
        if all(result[label]["status"] == "ok" for label in ("baseline", "candidate")):
            result["differences"] = compare.compare_series(temp / "baseline", temp / "candidate")
            result["exact_series"] = result["baseline"]["series"] == result["candidate"]["series"]
        c, s = result["candidate"], result["strict"]
        result["strict_consistent"] = ((c["status"] == s["status"] == "ok" and
              c["legacy_calls"] == 0 and c["series"] == s["series"]) or
             (s["status"] == "blocked_legacy_entry" and c.get("first_legacy") == s.get("first_legacy")))
    (args.reports / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    assert result["baseline"]["status"] == "ok", result["baseline"].get("error")
    assert result["candidate"]["status"] == "ok" and result["candidate"]["audit"]["passed"]
    assert result["strict_consistent"]
    assert all(not v["nonfinite_mismatch"] for v in result["differences"].values())

if __name__ == "__main__":
    main()
