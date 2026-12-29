"""Reconstruct surface film, latent heat and wet-node balances from saved results."""
import argparse
import json
from pathlib import Path

import numpy as np

from vtsimnx.archenv.archenv import humidity_ratio_from_rh


def audit(model, result):
    meta = json.loads(result.read_text(encoding="utf8"))
    if meta["status"] != "ok" or meta["index"] != model["simulation"]["index"]:
        raise ValueError("Incomplete result or different time axis")
    root = result.parent / meta["artifact_dir"]
    schema = json.loads((root / "schema.json").read_text(encoding="utf8"))
    steps = schema["length"]
    dt = model["simulation"]["index"]["timestep"]

    def series(name):
        keys = schema["series"][name.replace(".", "_")]["keys"]
        if len(keys) != len(set(keys)):
            raise ValueError(f"Ambiguous keys in {name}")
        if not keys:
            return {}
        data = np.memmap(root / (name + ".f32.bin"), "<f4", "r").reshape(steps, len(keys))
        return dict(zip(keys, data.T))

    x = series("humidity.x")
    t = series("thermal.temperature.layer")
    flux = series("humidity.flux")
    heat = {}
    for kind in ("capacity", "conduction", "convection", "radiation",
                 "heat_generation", "solar_gain", "nocturnal_loss"):
        heat.update(series("thermal.heat_rate." + kind))
    nodes = {n["key"]: n for n in model["nodes"]}
    branches = {b["key"]: b for b in model["thermal_branches"]}
    metrics = meta["metrics"]
    events = metrics["surface_condensation"]
    room = metrics["room_condensation"]
    surface_heat = {e["surface"]: np.zeros(steps) for e in events}
    water = {e["room"]: np.zeros(steps) for e in events + room}
    rate_error = heat_error = 0.
    seen = set()
    for e in events:
        i, a, s, key = e["step"] - 1, e["room"], e["surface"], e["branch"]
        r, q = e["kg_s"], e["latent_W"]
        branch = branches[key]
        if (not 0 <= i < steps or (i, key) in seen or not np.isfinite([r, q]).all()
                or r <= 0 or q <= 0 or {a, s} != {branch["source"], branch["target"]}
                or branch["subtype"] != "convection" or float(t[s][i]) <= 0):
            raise ValueError(f"Invalid surface event: {e}")
        seen.add((i, key))
        temperature = float(t[s][i])
        g = branch["conductance"] / 1006
        expected = g * max(0., float(x[a][i]) - humidity_ratio_from_rh(temperature, 100.))
        rate_error = max(rate_error, abs(r - expected))
        heat_error = max(heat_error, abs(q - r * (2500800 - 2366.8 * temperature)))
        surface_heat[s][i] += q
        water[a][i] -= r
    for e in room:
        water[e["room"]][e["step"] - 1] -= e["kg_s"]
    for b in model["thermal_branches"]:
        a, z, key = b["source"], b["target"], b["key"]
        if key in heat:
            if a in surface_heat:
                surface_heat[a] -= heat[key]
            if z in surface_heat:
                surface_heat[z] += heat[key]
        if "moisture_conductance" in b and (a in water or z in water):
            transfer = b["moisture_conductance"] * (x[a].astype(float) - x[z]) * b.get("enable", True)
            if a in water:
                water[a] -= transfer
            if z in water:
                water[z] += transfer
    for b in model["ventilation_branches"]:
        a, z, key = b["source"], b["target"], b["key"]
        if key not in flux:
            continue
        if a in water:
            water[a] -= flux[key]
        if z in water:
            water[z] += flux[key] + np.asarray(b.get("humidity_generation", 0)) * b.get("enable", True)
    if model.get("occupants"):
        if __package__:
            from .audit_standard_rooms import occupant_gains
        else:
            from audit_standard_rooms import occupant_gains
        air = series("thermal.temperature")
        moist = model["simulation"].get("coupling", {}).get("moist_enthalpy_enabled", False)
        for person in model["occupants"]:
            sensible, _, generation = occupant_gains(person, air, moist)
            if person["room"] in water:
                water[person["room"]] += generation
            for surface, weight in person["weights"].items():
                if surface in surface_heat:
                    surface_heat[surface] += weight * sensible
    for a, balance in water.items():
        mass = nodes[a].get("moisture_capacity", 0) or 1.2 * nodes[a]["v"]
        balance[1:] -= mass * np.diff(x[a].astype(float)) / dt

    # The first-step room inventory is not present in the saved series.
    # Fixed-temperature surfaces exchange heat with an external reservoir.
    return {
        "surface_events": len(events),
        "surface_count": len(surface_heat),
        "surface_drain_kg": sum(e["kg_s"] * dt for e in events),
        "bulk_air_drain_kg": sum(e["kg_s"] * dt for e in room),
        "max_film_rate_error_kg_s": float(rate_error),
        "max_latent_error_W": float(heat_error),
        "max_wet_surface_heat_residual_W": float(max(
            (np.abs(v).max() for s, v in surface_heat.items() if nodes[s].get("calc_t")), default=0.)),
        "max_wet_air_water_residual_kg_s": float(max(
            (np.abs(v[1:]).max(initial=0.) for v in water.values()), default=0.)),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("result", type=Path)
    args = parser.parse_args()
    with args.model.open(encoding="utf8") as f:
        print(json.dumps(audit(json.load(f), args.result), indent=2, allow_nan=False))
