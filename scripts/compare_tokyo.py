"""Audit paired annual runs, excluding warmup except for solver decisions."""
import json
import sys
from pathlib import Path

import numpy as np

import audit_standard_hvac
import audit_standard_rooms
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


def examine(case, left="sequential_hvac", right="auto_hvac"):
    model = json.loads(Path(case + ".json").read_bytes())
    rooms = tuple(n["key"] for n in model["nodes"] if n.get("v", 0) > 0
                  and all(n.get(k) for k in ("calc_p", "calc_t", "calc_x")))
    if len(rooms) != 13:
        raise ValueError(rooms)
    units = [n["key"] for n in model["nodes"] if n["type"] == "aircon"]
    start = model["simulation"]["warmup"]["steps"]
    report = {}
    pair = []
    for mode in (left, right):
        result = Path(case + "-" + mode) / "out.json"
        meta = json.loads(result.read_bytes())
        report[mode] = {
            "balances": {k: abs(v).max(axis=1).tolist()
                         for k, v in audit_standard_rooms.audit(model, result, rooms)},
            "hvac": audit_standard_hvac.audit(model, result),
            "selection": meta["metrics"].get("auto_hvac"),
        }
        root = result.parent / meta["artifact_dir"]
        schema = json.loads((root / "schema.json").read_bytes())["series"]

        def read(name, keys):
            labels = schema[name.replace(".", "_")]["keys"]
            raw = np.memmap(root / (name + ".f32.bin"), "<f4", "r").reshape(-1, len(labels))
            a = raw[start:, [labels.index(k) for k in keys]].astype(float)
            if a.shape != (8760, len(keys)) or not np.isfinite(a).all():
                raise ValueError(name)
            return a

        values = {k: read("aircon." + k, units)
                  for k in ("sensible_heat", "latent_heat", "power", "temperature_unmet")}
        t = values["T"] = read("thermal.temperature", rooms)
        x = values["x"] = read("humidity.x", rooms)
        values["RH"] = 100 * vapor_pressure_from_humidity_ratio_pa(x) / saturation_vapor_pressure_pa(t)
        report[mode]["max_RH_by_room"] = dict(zip(rooms, values["RH"].max(axis=0).tolist()))
        report[mode]["above100"] = int((values["RH"] > 100).sum())
        report[mode]["kWh"] = float(values["power"].sum()/1000)
        report[mode]["unmet"] = int((abs(values["temperature_unmet"]) > .1).sum())
        pair.append(values)
    a, b = pair
    report["per_room_diff"] = {k: dict(zip(rooms, abs(a[k] - b[k]).max(axis=0).tolist()))
                               for k in ("T", "x", "RH")}
    report["max_diff"] = {}
    for key in a:
        gap = abs(a[key] - b[key])
        i, j = np.unravel_index(gap.argmax(), gap.shape)
        report["max_diff"][key] = [float(gap[i, j]), int(i), (rooms if key in ("T", "x", "RH") else units)[j]]
    report["unmet_changes"] = int(((abs(a["temperature_unmet"]) > .1) != (abs(b["temperature_unmet"]) > .1)).sum())
    return report


if __name__ == "__main__":
    print(json.dumps(examine(*sys.argv[1:]), ensure_ascii=False, allow_nan=False, indent=2))
