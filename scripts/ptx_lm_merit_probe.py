"""Fixed annual subset for comparing PTX numerical merit work, not a merge gate."""
import collections
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile
import time

from scripts.verify_tokyo_matrix import audit, prepare, tokyo_annual
from scripts.paired_tokyo import verify_weather


def summarize(log):
    totals = collections.Counter()
    maxima = collections.Counter()
    rejections = collections.Counter()
    last = trial = ""
    recent = collections.deque(maxlen=5)
    fields = ("iterations", "evaluations", "physicalMeritSteps", "fdJacobianBuilds", "analyticMeritSteps")
    for line in log.open(errors="replace"):
        if "[ts=" in line:
            last = line.strip()
        if "[PTX rejection linearization]" in line:
            recent.append(line.strip())
        if "[beta-coupling]" not in line:
            continue
        trial = line.strip()
        totals["trials"] += 1
        for field in fields:
            hit = re.search(r"\b" + field + r"=(\d+)\b", line)
            if hit:
                value = int(hit.group(1))
                totals[field] += value
                maxima[field] = max(maxima[field], value)
        if "accepted=0" in line:
            reason = re.search(r"\brejection=(\S+)", line)
            rejections[reason.group(1) if reason else "unknown"] += 1
    return dict(totals=dict(totals), maxima=dict(maxima), rejections=dict(rejections),
                last=last, trial=trial, linearization=list(recent))


def main():
    system, gap_text, grade_text, density, method = sys.argv[1:]
    gap, grade = float(gap_text), int(grade_text)
    verify_weather()
    model = prepare(tokyo_annual.weather(), system, grade, gap)
    sim = model["simulation"]
    sim.setdefault("coupling", {})["moist_enthalpy_enabled"] = method == "enthalpy"
    sim.setdefault("log", {})["verbosity"] = 1
    if density == "moist":
        sim.update(ventilation_density="moist", ventilation_opening_density="upwind", ventilation_balance="mass")
    binary = Path("strict/vtsimnx_solver").resolve()
    row = dict(system=system, gap=gap, grade=grade, density=density, method=method)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        data = json.dumps(model, ensure_ascii=False, allow_nan=False).encode()
        row["input_sha256"] = hashlib.sha256(data).hexdigest()
        (root/"input.json").write_bytes(data)
        started = time.perf_counter()
        try:
            result = subprocess.run([binary, "input.json", "output.json"], cwd=root, capture_output=True, timeout=900)
        except subprocess.TimeoutExpired:
            result = None
        row["elapsed_s"] = time.perf_counter() - started
        logs = list(root.rglob("solver.log"))
        if len(logs) == 1:
            row["work"] = summarize(logs[0])
        else:
            row["work"] = {"log_count": len(logs)}
        out = root/"output.json"
        meta = json.loads(out.read_bytes()) if out.is_file() else {}
        if result is None:
            row.update(ok=False, physical=False, error="timeout")
        elif meta.get("status") != "ok":
            row.update(ok=False, physical=False, error=meta.get("error") or result.stderr.decode(errors="replace")[-400:] or str(result.returncode))
        else:
            try:
                a = audit(model, out, require_direct_ptx=True)
                over = sum(v[m]["above_rating_plus_1mW_h"] for v in a["hvac"]["equipment"].values() for m in ("heating","cooling"))
                valid = not (over or a["supersat"] or a["air_excess"] or a["coil_W"] > .1 or
                             any(v > t for v, t in zip(a["balances"], (.01, 1e-8, 1e-6))))
                row.update(ok=True, physical=valid, balances=a["balances"], coil=a["coil_W"], over=over,
                           supersat=a["supersat"], air_excess=a["air_excess"])
            except Exception as exc:
                row.update(ok=True, physical=False, audit_error=f"{type(exc).__name__}: {exc}")
    line = json.dumps(row, ensure_ascii=False, allow_nan=False)
    print("PTX_RESULT", line, flush=True)
    Path("results.jsonl").write_text(line+"\n")
    assert row["ok"] is True and row["physical"] is True


if __name__ == "__main__":
    main()
