"""Audit saved standard-house air states and drain events against an expanded input."""
import argparse
import json
import math
from pathlib import Path

import numpy as np

from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


def check_series(nodes, temperature, humidity, events, warmup, dt):
    """Arrays include warmup. Event steps are one-based, including warmup."""
    steps, width = temperature.shape
    if (width != len(nodes) or not width or len(set(nodes)) != width
            or humidity.shape != temperature.shape or not 0 <= warmup < steps
            or not math.isfinite(dt) or dt <= 0):
        raise ValueError("Inconsistent nodes or time axis")
    t, x = temperature.astype(float), humidity.astype(float)
    if not np.isfinite(t).all() or not np.isfinite(x).all() or x.min() < 0:
        raise ValueError("Nonphysical air state")
    rh = 100 * vapor_pressure_from_humidity_ratio_pa(x) / saturation_vapor_pressure_pa(t)
    if not np.isfinite(rh).all():
        raise ValueError("Invalid relative humidity")
    summary = {}
    for j, name in enumerate(nodes):
        series = rh[warmup:, j]
        summary[name] = dict(above_100_h=int(np.count_nonzero(series > 100)),
                             peak_RH_pct=float(series.max()), peak_step=int(series.argmax()) + warmup + 1,
                             drain_steps=0, drain_kg=0., latent_Wh=0.)
    seen = set()
    max_error = 0.
    for event in events:
        step, key = event["step"], event["room"]
        rate, heat = event["kg_s"], event["latent_W"]
        if (type(step) is not int or not 1 <= step <= steps or key not in summary
                or (step, key) in seen or not math.isfinite(rate) or not math.isfinite(heat)
                or rate <= 0 or heat <= 0):
            raise ValueError(f"Invalid drain event {event}")
        seen.add((step, key))
        i, j = step - 1, nodes.index(key)
        # Allow for the float32 representation of T in the saved series.
        error = abs(heat - rate * (2500800 - 2366.8 * t[i, j]))
        if not 99.999 <= rh[i, j] <= 100 or error > 1e-6 + rate * 2366.8 * abs(np.spacing(np.float32(t[i, j]))):
            raise ValueError(f"Inconsistent saturation or latent heat at {key}, step {step}")
        max_error = max(max_error, error)
        if i >= warmup:
            summary[key]["drain_steps"] += 1
            summary[key]["drain_kg"] += rate * dt
            summary[key]["latent_Wh"] += heat * dt / 3600
    return dict(nodes=summary, max_heat_error_W=float(max_error),
                warmup_above_100=int(np.count_nonzero(rh[:warmup] > 100)))


def audit(model, result):
    sim = model["simulation"]
    meta = json.loads(result.read_text(encoding="utf8"))
    if meta["status"] != "ok" or meta["index"] != sim["index"]:
        raise ValueError("Incomplete result or different time axis")
    root = result.parent / meta["artifact_dir"]
    schema = json.loads((root / "schema.json").read_text(encoding="utf8"))["series"]
    nodes = [n["key"] for n in model["nodes"] if n.get("type") == "normal" and n.get("v", 0) > 0
             and n.get("calc_x") and n.get("calc_t")]

    def read(name):
        keys = schema[name.replace(".", "_")]["keys"]
        if len(keys) != len(set(keys)):
            raise ValueError("Ambiguous series keys")
        series = np.memmap(root / (name + ".f32.bin"), "<f4", "r")
        return series.reshape(sim["index"]["length"], len(keys))[:, [keys.index(k) for k in nodes]]

    return check_series(nodes, read("thermal.temperature"), read("humidity.x"),
                        meta["metrics"].get("room_condensation", []),
                        sim["warmup"]["steps"], sim["index"]["timestep"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    with args.model.open(encoding="utf8") as f:
        print(json.dumps(audit(json.load(f), args.result), ensure_ascii=False, indent=2, allow_nan=False))
