"""Paired synthetic annual regression, including original #1018/#1019 controls."""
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
    parser.add_argument("--case", required=True)
    parser.add_argument("--reports", type=Path, required=True)
    args = parser.parse_args()
    args.reports.mkdir(parents=True, exist_ok=True)
    house = args.case.split("-")[1]
    name, model, kind = next(row for row in probe.synthetic_cases(house) if row[0] == args.case)
    data = probe.dump(model)
    result = {"case": name, "input_sha256": hashlib.sha256(data).hexdigest(),
              "steps": model["simulation"]["index"]["length"]}
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp)
        for label, exe in (("baseline", args.baseline), ("candidate", args.candidate)):
            d = args.reports / label
            d.mkdir(exist_ok=True)
            result[label] = probe.run(exe.resolve(strict=True), data, model, kind, "release", name, d, temp / label)
            print(label, result[label]["status"], result[label].get("error"), result[label].get("audit"), flush=True)
        if all(result[label]["status"] == "ok" for label in ("baseline", "candidate")):
            result["differences"] = compare.compare_series(temp / "baseline", temp / "candidate")
            result["exact_series"] = result["baseline"]["series"] == result["candidate"]["series"]
    (args.reports / "comparison.json").write_text(json.dumps(result, indent=2, ensure_ascii=False))
    assert result["baseline"]["status"] == "ok", result["baseline"].get("error")
    assert result["candidate"]["status"] == "ok" and result["candidate"]["audit"]["passed"], result["candidate"].get("error")
    assert all(not v["nonfinite_mismatch"] for v in result["differences"].values())
    print("exact_series:", result["exact_series"], flush=True)

if __name__ == "__main__":
    main()
