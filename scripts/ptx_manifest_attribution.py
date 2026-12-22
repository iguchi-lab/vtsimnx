"""Manifest-aware difference inventory for a fixed successful PTX candidate."""
import collections
import concurrent.futures
import json
from pathlib import Path
import os
import shutil
import subprocess
import tempfile

import numpy as np
from engine.tools import compare_solvers as cs


def row_identity(row):
    label = row["name"]
    suffix = label.rpartition(" [")[2]
    if suffix.endswith("]") and "=" in suffix:
        return row["key"], suffix[:-1]
    return row["key"], ""


def case_identity(path):
    if path.suffix == ".mode":
        return path.stem.split(".")[0], ", ".join(path.read_text().splitlines())
    return path.stem, ""


def execute(binary, path, root, flags):
    root.mkdir()
    shutil.copyfile(path, root / "input.json")
    sidecar = path.with_name(path.stem + ".series.f64.bin")
    if sidecar.exists():
        shutil.copyfile(sidecar, root / "input.series.f64.bin")
    env = os.environ.copy()
    for key in cs.BETA_KEYS:
        env.pop("VTSIMNX_BETA_" + key, None)
    for flag in flags:
        key, value = flag.split("=", 1)
        if key not in cs.BETA_KEYS or value not in (cs.MODES if key == "COUPLING" else ("0", "1")):
            raise ValueError("unsupported recorded flag")
        env["VTSIMNX_BETA_" + key] = value
    p = subprocess.run([str(binary), "input.json", "output.json"], cwd=root, env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=cs.TIMEOUT_S)
    out = root / "output.json"
    if not out.is_file():
        raise RuntimeError(f"no output (exit {p.returncode})")
    meta = json.loads(out.read_bytes())
    if meta.get("status") != "ok":
        raise RuntimeError(str(meta.get("error_code") or meta.get("error")))
    art = root / meta["artifact_dir"]
    schema = json.loads((art / "schema.json").read_bytes())
    fields = {}
    length = int(schema["length"])
    for field, desc in schema["series"].items():
        keys = desc["keys"]
        if len(set(keys)) != len(keys):
            raise ValueError(f"duplicate column in {field}")
        fname = meta["result_files"].get(field)
        if not keys:
            if fname and (not (art/fname).is_file() or (art/fname).stat().st_size):
                raise ValueError(f"invalid empty column series {field}")
            continue
        if not fname or not (art/fname).is_file() or (art/fname).stat().st_size != 4*length*len(keys):
            raise ValueError(f"missing or invalid manifest series {field}")
        fields[field] = (list(keys), np.memmap(art/fname, dtype="<f4", mode="r", shape=(length, len(keys))), fname)
    return fields


def compare_field(name, a, b):
    ak, x, filename = a
    bk, y, _ = b
    if set(ak) != set(bk) or x.shape != y.shape:
        raise ValueError(f"schema mismatch: {name}")
    columns = None if ak == bk else [bk.index(k) for k in ak]
    changed = mismatch = both_nonfinite = 0
    max_gap = 0.
    maximum = None
    for start in range(0, len(x), 128):
        left = x[start:start+128].astype(np.float64)
        right = y[start:start+128].astype(np.float64)
        if columns is not None:
            right = right[:, columns]
        finite_l, finite_r = np.isfinite(left), np.isfinite(right)
        mismatch += int(np.count_nonzero(finite_l ^ finite_r))
        both_nonfinite += int(np.count_nonzero(~finite_l & ~finite_r))
        good = finite_l & finite_r
        gap = np.zeros_like(left)
        np.subtract(left, right, out=gap, where=good)
        np.abs(gap, out=gap)
        changed += int(np.count_nonzero(gap))
        v = float(gap.max(initial=0.))
        if v > max_gap:
            i, j = np.unravel_index(gap.argmax(), gap.shape)
            max_gap = v
            maximum = {"step":start+int(i)+1, "column":ak[j], "base":float(left[i,j]),
                       "ptx":float(right[i,j]), "delta":v}
    return {"field":name, "file":filename, "changed_samples":changed, "samples":int(x.size),
            "max":maximum, "nonfinite_mismatch":mismatch, "both_nonfinite":both_nonfinite,
            "column_reordered":columns is not None}


def replay(entry):
    identity, row, path = entry
    report = {"key":identity[0], "flags":identity[1], "name":row["name"]}
    flags = path.read_text().splitlines() if path.suffix == ".mode" else []
    inp = path.with_name(identity[0] + ".json")
    try:
        with tempfile.TemporaryDirectory(prefix="ptx-attribution-") as temp:
            root = Path(temp)
            a = execute(Path("base/vtsimnx_solver").resolve(), inp, root/"a", flags)
            b = execute(Path("strict/vtsimnx_solver").resolve(), inp, root/"b", flags)
            if a.keys() != b.keys():
                raise ValueError(f"manifest fields mismatch {sorted(a.keys() ^ b.keys())}")
            details = [compare_field(k,a[k],b[k]) for k in sorted(a)]
            groups = {}
            for d in details:
                if d["max"] is not None:
                    group = cs.group_of(d["file"].removesuffix(".f32.bin"))
                    groups[group] = max(groups.get(group,0.),d["max"]["delta"])
            report.update(fields=[d for d in details if d["max"] is not None or d["nonfinite_mismatch"]
                                  or d["both_nonfinite"] or d["column_reordered"]],
                          field_count=len(details), groups=groups,
                          group_match=groups==row["differences"],
                          nonfinite_mismatch=sum(d["nonfinite_mismatch"] for d in details),
                          reordered=sum(d["column_reordered"] for d in details))
            # Explicitly release memmaps before TemporaryDirectory cleanup.
            del a,b
    except Exception as e:
        report["error"] = f"{type(e).__name__}: {e}"
    return report


def main():
    rows = [json.loads(l) for l in Path("old/results.jsonl").read_text().splitlines()]
    expected = [r for r in rows if r["base"] and r["ok"] and r["changed"]]
    assert len(rows)==2365 and len(expected)==1083
    inventory = {row_identity(r):r for r in expected}
    assert len(inventory)==1083, "duplicate fixed changed identity"
    paths = sorted(Path("cases").glob("*.json")) + sorted(Path("cases").glob("*.mode"))
    found = {case_identity(p):p for p in paths}
    assert len(found)==len(paths), "ambiguous recorded case identity"
    missing = inventory.keys() - found.keys()
    if missing:
        print("MISSING_IDENTITIES",json.dumps(sorted(missing),ensure_ascii=False),flush=True)
    entries = [(key,row,found[key]) for key,row in inventory.items() if key in found]
    houses = [v for v in entries if v[0][0].startswith("house-")]
    tests = [v for v in entries if not v[0][0].startswith("house-")]
    results = []
    with Path("series-attribution.jsonl").open("w", encoding="utf-8") as f:
        def emit(r):
            results.append(r)
            f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+"\n")
            print("SERIES_DIAG",json.dumps({"key":r["key"],"flags":r["flags"],
                 "field_count":r.get("field_count"),"changed_fields":sum(d["max"] is not None for d in r.get("fields",[])),
                 "group_match":r.get("group_match"),"error":r.get("error"),
                 "nonfinite_mismatch":r.get("nonfinite_mismatch")},ensure_ascii=False),flush=True)
        for entry in houses:
            emit(replay(entry))
        with concurrent.futures.ThreadPoolExecutor(4) as pool:
            for r in pool.map(replay,tests):
                emit(r)
    field_counts = collections.Counter()
    field_max = {}
    for r in results:
        for d in r.get("fields",[]):
            if d["max"] is not None:
                field_counts[d["field"]] += 1
                if d["max"]["delta"] > field_max.get(d["field"],{}).get("delta",-1.):
                    field_max[d["field"]] = dict(d["max"], key=r["key"], flags=r["flags"])
    summary = {"expected":len(expected),"replayed":len(results),"missing_inputs":len(missing),
               "errors":sum("error" in r for r in results),
               "exact_group_match":sum(r.get("group_match",False) for r in results),
               "nonfinite_mismatch_cases":sum(bool(r.get("nonfinite_mismatch")) for r in results),
               "column_reordered_cases":sum(bool(r.get("reordered")) for r in results),
               "changed_field_counts":dict(field_counts),"maxima_by_field":field_max}
    Path("series-attribution-summary.json").write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False))
    print("SERIES_DIAG_SUMMARY",json.dumps(summary,ensure_ascii=False,allow_nan=False),flush=True)
    assert len(results)==len(expected) and not summary["errors"] and not summary["nonfinite_mismatch_cases"]
    # Reproducing the previous grouped values establishes provenance, not
    # physical validity. A mismatch is visible and cannot silently pass.
    assert summary["exact_group_match"]==len(expected)


if __name__ == "__main__":
    main()
