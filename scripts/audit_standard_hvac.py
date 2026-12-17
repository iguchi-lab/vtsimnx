"""Check standard-house room saturation and equipment ratings from saved f32 output.

Run with the expanded solver input and out.json. Fixed heating/cooling schedules,
one hour steps and no reheat are assumed, as in the 48 cases of #280 (㉗).
"""
import argparse
import json
from pathlib import Path

import numpy as np

if __package__:
    from .audit_standard_rooms import ROOMS
else:
    from audit_standard_rooms import ROOMS
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa, vapor_pressure_from_humidity_ratio_pa


def check_series(temperature, humidity, units, power, sensible, latent):
    """Input arrays exclude warmup. Equipment arrays follow the order in units."""
    hours = len(temperature)
    if not hours or not units:
        raise ValueError("Missing hours or equipment")
    for data in (temperature, humidity, power, sensible, latent):
        width = len(ROOMS) if data is temperature or data is humidity else len(units)
        if data.shape != (hours, width) or not np.isfinite(data).all():
            raise ValueError("Invalid shape or non-finite output")
    if humidity.min() < 0:
        raise ValueError("Negative humidity ratio")
    rh = (100 * vapor_pressure_from_humidity_ratio_pa(humidity.astype(float))
          / saturation_vapor_pressure_pa(temperature.astype(float)))
    if not np.isfinite(rh).all():
        raise ValueError("Invalid relative humidity")
    hour, room = np.unravel_index(rh.argmax(), rh.shape)
    total = sensible.astype(float) + latent
    if total.min() < 0:
        raise ValueError("Expected unsigned processed heat")
    equipment = {}
    for i, (key, unit) in enumerate(units.items()):
        mode = np.asarray(unit["mode"])
        if mode.shape != (hours,) or not np.isin(mode, [0, 1, 2]).all():
            raise ValueError(f"Unsupported schedule for {key}")
        q = total[:, i]
        result = {"power_kWh": float(power[:, i].sum(dtype=float) / 1000),
                  "off_max_W": float(q[mode == 0].max(initial=0))}
        for code, name in enumerate(("heating", "cooling"), 1):
            spec = unit["Q"][name]
            limit = 1000 * (spec["max"] if "max" in spec else spec["rtd"])
            if not np.isfinite(limit) or limit <= 0:
                raise ValueError(f"Invalid rating for {key}")
            load = q[mode == code]
            result[name] = {"rating_W": limit, "peak_W": float(load.max(initial=0)),
                            "processed_kWh": float(load.sum() / 1000),
                            "above_rating_plus_1mW_h": int(np.count_nonzero(load > limit + 0.001))}
        equipment[key] = result
    return {"max_RH_pct": float(rh[hour, room]), "room": ROOMS[room], "hour": int(hour),
            "above_100_room_hours": int(np.count_nonzero(rh > 100)), "equipment": equipment}


def audit(model, result):
    sim = model["simulation"]
    meta = json.loads(result.read_text(encoding="utf8"))
    steps, start = sim["index"]["length"], sim["warmup"]["steps"]
    if (meta["status"] != "ok" or meta["index"] != sim["index"]
            or sim["index"]["timestep"] != 3600 or not 0 <= start < steps):
        raise ValueError("Expected successful hourly run and matching index")
    root = result.parent / meta["artifact_dir"]
    schema = json.loads((root / "schema.json").read_text(encoding="utf8"))["series"]
    units = {n["key"]: {"mode": n["mode"][start:], "Q": n["ac_spec"]["Q"]}
             for n in model["nodes"] if n["type"] == "aircon"}

    def read(name, keys):
        names = schema[name.replace(".", "_")]["keys"]
        if len(set(names)) != len(names) or (name.startswith("aircon.") and set(names) != set(keys)):
            raise ValueError(f"Unexpected keys for {name}")
        data = np.memmap(root / (name + ".f32.bin"), "<f4", "r").reshape(steps, len(names))
        return data[start:, [names.index(k) for k in keys]]

    if np.any(read("aircon.reheat", units) != 0):
        raise ValueError("Reheat needs a separate heat accounting")
    return check_series(read("thermal.temperature", ROOMS), read("humidity.x", ROOMS), units,
                        read("aircon.power", units), read("aircon.sensible_heat", units),
                        read("aircon.latent_heat", units))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    with args.model.open(encoding="utf8") as f:
        print(json.dumps(audit(json.load(f), args.result), ensure_ascii=False, indent=2, allow_nan=False))
