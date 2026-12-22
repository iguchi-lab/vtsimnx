"""Replay three exact inventory inputs whose coil/airflow differences increased."""
import json
from pathlib import Path
import tempfile

from scripts.ptx_manifest_attribution import execute
from scripts.ptx_outer_house_attribution import compare, details, clean

EXPECTED = {
  "3a83e7381eb5cb9be2fa24e1069ac8cc644700081d0981fee4ac731c8d1f9280": {
    "name": "tests_py/test_coil_boundary.py::test_wet_coil[3600-coil_aoaf] (call)",
    "groups": {
      "その他": 71.87513732910156,
      "熱量・電力 [W]": 661.0206298828125,
      "温度 [K]": 7.151943206787109,
      "風量 [m³/s]": 0.18211153149604797
    }
  },
  "8ee42261e81b03e1f846c7753b4664e1843677736bd7bd4440a31ecc0f44f857": {
    "name": "tests_py/test_coil_boundary.py::test_wet_coil[3600-bf_fixed] (call)",
    "groups": {
      "その他": 71.87513732910156,
      "熱量・電力 [W]": 672.619140625,
      "温度 [K]": 7.151943206787109,
      "風量 [m³/s]": 0.18211153149604797
    }
  },
  "e5cfa1e16f07ebe588c7d38fbade8fd206a26584c4011cb75dbeabbf1a26c461": {
    "name": "tests_py/test_coil_boundary.py::test_wet_coil[3600-bf] (call)",
    "groups": {
      "その他": 71.87513732910156,
      "熱量・電力 [W]": 661.5130615234375,
      "温度 [K]": 7.151943206787109,
      "風量 [m³/s]": 0.18211153149604797
    }
  }
}
SOLVERS = ("base", "first", "compat")

def main():
    reports = []
    for key, expected in EXPECTED.items():
        case = Path("cases", key + ".json")
        assert case.is_file(), (key, "recorded input not reproduced")
        model = json.loads(case.read_bytes())
        with tempfile.TemporaryDirectory(prefix="wet-coil-attribution-") as tmp:
            root = Path(tmp)
            data = {s: execute(Path(s, "vtsimnx_solver").resolve(), case, root/s, []) for s in SOLVERS}
            first_groups, first_delta = compare(data["base"], data["first"])
            compat_groups, compat_delta = compare(data["base"], data["compat"])
            _, delta = compare(data["first"], data["compat"])
            steps = list(range(1, len(next(iter(data["base"].values()))[1])+1))
            control = {s: details(root/s, data[s], model, steps, s!="base") for s in SOLVERS}
            report = dict(key=key, name=expected["name"], first_groups=first_groups, compat_groups=compat_groups,
                          exact=compat_groups==expected["groups"], first_delta=first_delta, compat_delta=compat_delta,
                          delta=delta, control=control)
            reports.append(report)
            print("WET_COIL_CONTROL_DIAG", json.dumps(clean({
                "key": key, "name": expected["name"], "first_groups":first_groups, "compat_groups":compat_groups,
                "exact":report["exact"], "maxima": {d["field"]:d["max"] for d in delta if d["max"] is not None},
                "coils":{s:control[s]["coils"] for s in SOLVERS}}), ensure_ascii=False, allow_nan=False), flush=True)
            Path("outer-wet-coil.json").write_text(json.dumps(clean(reports),ensure_ascii=False,allow_nan=False))
    assert len(reports)==3 and all(r["exact"] for r in reports)

if __name__=="__main__":
    main()
