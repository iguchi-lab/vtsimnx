"""Verification-only cross-check for #658. No changes to solver or physics tolerances."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

def digest_obj(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()

def physical(audit):
    assert all(abs(x) <= y for x, y in zip(audit["balances"], (.01, 1e-8, 1e-6), strict=True)), audit["balances"]
    assert audit["supersat"] == audit["air_excess"] == 0
    assert sum(v[m]["above_rating_plus_1mW_h"] for v in audit["hvac"]["equipment"].values()
               for m in ("heating", "cooling")) == 0

def key_for(row, mode):
    if mode == "fixed":
        system, grade, gap = row["case"].split("-")
        return mode, system, row["method"], int(grade), float(gap)
    return mode, row["system"], row["method"], int(row["grade"]), float(row["gap"])

def load_rows(root):
    out = {}
    for mode in ("fixed", "auto"):
        for path in (root / mode).rglob("*.json"):
            row = json.loads(path.read_bytes())
            key = key_for(row, mode)
            assert key not in out, key
            for label in ("base", "head"):
                files = row[label]["files"]
                assert len(files) == 30 and "schema.json" in files, (path, label)
                physical(row[label]["audit"])
                if mode == "auto":
                    assert row[label]["status"] == "ok" and row[label]["returncode"] == 0
                assert row[label]["pressure"]["pressure_ceres_calls"] == 0
            out[key] = row
    return out

def seconds(row, mode, label):
    data = row[label]
    return data["timing_ms" if mode == "fixed" else "timings"]["simulation_total"] / 1000

def manifest():
    initial, removal = load_rows(Path("initial")), load_rows(Path("removal"))
    expected = {("fixed", s, m, g, float(gap))
                for s in ("ac4", "05p") for m in ("sensible", "enthalpy")
                for g in (4, 5, 6, 7) for gap in (8, 0, 4, 1, 2, .5)}
    expected |= {("auto", s, m, g, 1.) for s in ("ac4", "05p")
                 for m in ("sensible", "enthalpy") for g in (4, 6, 7)}
    expected |= {("auto", s, m, 6, 0.) for s in ("ac4", "05p") for m in ("sensible", "enthalpy")}
    assert initial.keys() == removal.keys() == expected, (expected - initial.keys(), expected - removal.keys())
    groups = {}
    include = []
    differences = []
    cross_runner_mismatches = []
    exact_same_input = 0
    for key in sorted(expected):
        mode, system, method, grade, gap = key
        a, b = initial[key], removal[key]
        field = "input" if mode == "fixed" else "input_sha256"
        input_match = a[field] == b[field]
        eigen_match = a["head"]["files"] == b["head"]["files"]
        klu_match = a["base"]["files"] == b["base"]["files"]
        three_way = not (input_match and eigen_match and klu_match)
        if three_way:
            cross_runner_mismatches.append(dict(case=key,input_match=input_match,eigen_match=eigen_match,klu_match=klu_match,
                                                initial_input=a[field],removal_input=b[field]))
        else:
            exact_same_input += 1
        # A cross-run mismatch is not accepted. Re-run all three executables
        # on one runner and one byte-identical input below.
        assert a["base"]["files"]["schema.json"] == a["head"]["files"]["schema.json"], ("schema mismatch", key)
        changed = [f for f in a["base"]["files"] if a["base"]["files"][f] != a["head"]["files"][f]]
        if changed:
            differences.append({"case": key, "changed": changed})
        measurements = {"old_base": seconds(a, mode, "base"), "old_eigen": seconds(a, mode, "head"),
                        "new_base": seconds(b, mode, "base"), "removed": seconds(b, mode, "head")}
        groups.setdefault((mode, system, method), []).append(measurements)
        outlier = (measurements["old_eigen"] > 1.1 * measurements["old_base"]
                   or measurements["removed"] > 1.1 * measurements["new_base"])
        representative = grade == 6 and gap == 1
        # Numeric recheck for every non-identical KLU/Eigen pair. Counterbalanced
        # repeat also checks performance outliers and one case in each group.
        if changed or outlier or representative or three_way:
            include.append(dict(mode=mode, system=system, method=method, grade=grade, gap=gap,
                                input_hash=a[field], removal_input_hash=b[field],
                                base_hash=digest_obj(a["base"]["files"]),
                                old_eigen_hash=digest_obj(a["head"]["files"]),
                                head_hash=digest_obj(b["head"]["files"]),
                                repeat=bool(outlier or representative),three_way=three_way))
    summary = {"cases": len(expected), "old_eigen_vs_removed_exact_same_input": exact_same_input,
               "cross_runner_mismatches": cross_runner_mismatches,
               "klu_vs_eigen_exact": len(expected)-len(differences),
               "differing_cases": differences,
               "groups": [{"group": group, "count": len(rows),
                           **{k: sum(r[k] for r in rows)/len(rows) for k in rows[0]}}
                          for group, rows in sorted(groups.items())], "rechecks": include}
    Path("cross-summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print("CROSS_SUMMARY",json.dumps(summary, ensure_ascii=False), flush=True)
    with open(os.environ["GITHUB_OUTPUT"], "a") as f:
        f.write("matrix="+json.dumps({"include": include}, separators=(",", ":"))+"\n")

def compare_series(base, head):
    import numpy as np
    # Cross-backend rounding checks ONLY. The independent physical audit
    # above is unchanged. 4 binary32 eps relative + unit-specific tiny
    # absolute floor near zero; evaluation is elementwise, including warmup.
    floors = {
        "aircon.cop": 1e-6, "aircon.humidity_unmet": 1e-8,
        "aircon.latent_heat": 1e-4, "aircon.power": 1e-4, "aircon.reheat": 1e-4,
        "aircon.room_rh": 1e-5, "aircon.sensible_heat": 1e-4,
        "aircon.temperature_unmet": 1e-5, "concentration.c": 1e-8,
        "concentration.flux": 1e-8, "hrv.latent_heat": 1e-4, "hrv.sensible_heat": 1e-4,
        "humidity.flux": 1e-9, "humidity.x": 1e-8, "vent.flow_rate": 1e-8,
        "vent.mass_flow_rate": 1e-8, "vent.pressure": 1e-5,
    }
    results = {}
    for path in sorted(base.glob("*.f32.bin")):
        name = path.name.removesuffix(".f32.bin")
        other = head / path.name
        assert path.stat().st_size == other.stat().st_size, name
        if not path.stat().st_size:
            results[name] = {"count": 0, "different": 0, "max_abs": 0., "max_bound_ratio": 0.}
            continue
        x = np.memmap(path, dtype="<f4", mode="r")
        y = np.memmap(other, dtype="<f4", mode="r")
        assert x.shape == y.shape
        if name == "aircon.operating_mode":
            assert np.array_equal(x,y), "operating modes differ"
            results[name] = {"count": len(x), "different": 0, "max_abs": 0., "max_bound_ratio": 0.}
            continue
        floor = (1e-5 if name.startswith("thermal.temperature") else
                 1e-4 if name.startswith("thermal.heat_rate.") else floors[name])
        max_abs = 0.
        max_ratio = 0.
        different = 0
        for start in range(0, len(x), 1000000):
            a = np.asarray(x[start:start+1000000], dtype=float)
            b = np.asarray(y[start:start+1000000], dtype=float)
            for predicate in (np.isnan, np.isposinf, np.isneginf):
                assert np.array_equal(predicate(a), predicate(b)), (name,"nonfinite mismatch")
            mask = np.isfinite(a)
            a, b = a[mask], b[mask]
            delta = abs(a-b)
            bound = floor + 4*np.finfo(np.float32).eps*np.maximum(abs(a),abs(b))
            max_abs = max(max_abs, float(delta.max(initial=0.)))
            max_ratio = max(max_ratio, float((delta/bound).max(initial=0.)))
            different += int(np.count_nonzero(delta))
        results[name] = dict(count=len(x), different=different, max_abs=max_abs, max_bound_ratio=max_ratio)
    assert len(results) == 29, len(results)
    # Compare actual yearly energy by equipment and operating mode, not only
    # maxima of individual steps (unit W times 1 hour /1000 = kWh).
    schema = json.loads((base/"schema.json").read_bytes())["series"]
    units = schema["aircon_operating_mode"]["keys"]
    modes = np.memmap(base/"aircon.operating_mode.f32.bin", dtype="<f4", mode="r").reshape(9168,-1)[408:]
    energy = {}
    for name in ("aircon.power", "aircon.sensible_heat", "aircon.latent_heat"):
        cols = schema[name.replace(".","_")]["keys"]
        a = np.memmap(base/(name+".f32.bin"), dtype="<f4", mode="r").reshape(9168,-1)[408:]
        b = np.memmap(head/(name+".f32.bin"), dtype="<f4", mode="r").reshape(9168,-1)[408:]
        for m in (0,1,2):
            for i, unit in enumerate(units):
                k = cols.index(unit)
                mask = modes[:,i] == m
                change = abs(float(a[mask,k].sum(dtype=float)-b[mask,k].sum(dtype=float)))/1000
                energy[name+"/"+unit+"/"+str(m)] = change
    worst_energy = max(energy.values(), default=0.)
    return results, worst_energy

def recheck():
    import numpy as np
    from scripts.paired_tokyo import verify_weather, digest, pressure_counts
    from scripts.verify_tokyo_matrix import prepare, tokyo_annual, audit
    case = json.loads(os.environ["CASE"])
    verify_weather()
    mode, system, method, grade, gap = (case[k] for k in ("mode","system","method","grade","gap"))
    model = prepare(tokyo_annual.weather(), system, grade, int(gap) if float(gap).is_integer() else gap)
    if mode == "auto":
        model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"] = method == "enthalpy"
        model["simulation"].setdefault("log",{})["verbosity"] = 0
        for n in model["nodes"]:
            if n["type"] == "aircon":
                n.pop("pre_temp",None)
                n.update(heating_setpoint=20.,cooling_setpoint=27.,mode=[3]*9168,control_mode="temperature_priority")
    elif method == "enthalpy":
        model["simulation"].setdefault("coupling",{})["moist_enthalpy_enabled"] = True
    data = json.dumps(model,ensure_ascii=False,allow_nan=False).encode()
    input_hash = hashlib.sha256(data).hexdigest()
    # An input hash mismatch between different runners may originate in
    # numerical/weather preparation. Comparison must share the actual bytes.
    three_way = case.get("three_way",False) or input_hash != case["input_hash"]
    env = {k:v for k,v in os.environ.items() if not k.startswith("VTSIMNX_")}
    row = dict(case=case, actual_input_sha256=input_hash, runs=[])
    # If a pair is repeated, ABBA on one runner; reverse the starting member
    # for individual systems. Otherwise repeat only the one numeric pair.
    order = ["base","head"] if system == "05p" else ["head","base"]
    if case["repeat"]:
        order += list(reversed(order))
    if three_way:
        order += ["old_eigen"]
    with tempfile.TemporaryDirectory() as tmp:
        paths = {}
        for i,label in enumerate(order):
            root = Path(tmp,str(i))
            root.mkdir()
            exe = (Path("old-binaries","head","vtsimnx_solver") if label=="old_eigen" else
                   Path("binaries",label,"vtsimnx_solver")).resolve(strict=True)
            (root/"input.json").write_bytes(data)
            start=time.monotonic()
            with (root/"err.txt").open("wb") as err:
                subprocess.run(["/usr/bin/time","-f","%M","-o","rss.txt",str(exe),"input.json","out.json"],
                               cwd=root,env=env,stdout=subprocess.DEVNULL,stderr=err,check=True,timeout=1800)
            elapsed=time.monotonic()-start
            out=root/"out.json"
            meta=json.loads(out.read_bytes())
            assert meta["status"]=="ok" and meta["metrics"]["solve_timesteps"]==9168
            pressure_counts(meta["metrics"],require_no_ceres=True)
            art=root/meta["artifact_dir"]
            files={p.name:digest(p) for p in art.glob("*.f32.bin")}
            files["schema.json"]=digest(art/"schema.json")
            if label in paths:
                old_files={p.name:digest(p) for p in paths[label].glob("*.f32.bin")}
                old_files["schema.json"]=digest(paths[label]/"schema.json")
                assert files==old_files, ("same-run repeat not reproducible",label)
            matches_prior = digest_obj(files)==case[label+"_hash"]
            audit_model=model
            if mode=="auto":
                schema=json.loads((art/"schema.json").read_bytes())["series"]
                keys=schema["aircon_operating_mode"]["keys"]
                modes=np.memmap(art/"aircon.operating_mode.f32.bin",dtype="<f4",mode="r").reshape(9168,len(keys))
                assert np.isin(modes,[0,1,2]).all()
                audit_model=dict(model)
                audit_model["nodes"]=[dict(n,mode=modes[:,keys.index(n["key"])].astype(int).tolist())
                                     if n["type"]=="aircon" else n for n in model["nodes"]]
            res=audit(audit_model,out)
            physical(res)
            loop=next(t["duration_ms"] for t in meta["timings"] if t["name"]=="simulation_total")/1000
            row["runs"].append(dict(label=label,seconds=elapsed,loop_seconds=loop,
                                rss_kib=int((root/"rss.txt").read_text().strip()),balances=res["balances"],
                                matches_prior=matches_prior,
                                phases_ms={k:meta["metrics"].get(k) for k in ("pressure_ms","thermal_ms","humidity_ms","aircon_ms")},
                                direct_counts={k:v for k,v in meta["metrics"].items() if k.startswith("thermal_") and isinstance(v, (int,float))}))
            paths[label]=art
        if three_way:
            def hashes(art):
                result={p.name:digest(p) for p in art.glob("*.f32.bin")}
                result["schema.json"]=digest(art/"schema.json")
                return result
            row["old_eigen_vs_removed_exact_same_input"] = hashes(paths["old_eigen"])==hashes(paths["head"])
            assert row["old_eigen_vs_removed_exact_same_input"], ("old Eigen vs removal mismatch on identical input",case)
        else:
            assert all(r["matches_prior"] for r in row["runs"]), ("not reproducible across runs",case)
            row["old_eigen_vs_removed_exact_same_input"] = True
        row["differences"], row["max_annual_unit_mode_energy_delta_kWh"]=compare_series(paths["base"],paths["head"])
        row["means"]={label:statistics.mean([r["loop_seconds"] for r in row["runs"] if r["label"]==label])
                      for label in ("base","head")}
        Path("recheck.json").write_text(json.dumps(row,ensure_ascii=False,indent=2))
        print("CROSS_RECHECK",json.dumps(row,ensure_ascii=False),flush=True)
        assert all(v["max_bound_ratio"] <= 1. for v in row["differences"].values()), "beyond rounding check"
        assert row["max_annual_unit_mode_energy_delta_kWh"] <= .001, "annual equipment energy changed > 1 Wh"

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("action",choices=["manifest","recheck"])
    args=parser.parse_args()
    (manifest if args.action=="manifest" else recheck)()
