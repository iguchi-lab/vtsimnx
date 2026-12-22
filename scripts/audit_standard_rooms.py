"""Reassemble air-node balances from 05P solver artifacts (expanded input)."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOMS = ("LD", "和室", "寝室", "子供室1", "子供室2", "2階ホール", "洗面所", "ホール")


def audit(model, result, rooms=ROOMS):
    sim = model["simulation"]
    steps = sim["index"]["length"]
    start = sim.get("warmup", {}).get("steps", 0)
    dt = sim["index"]["timestep"]
    if not 0 <= start < steps:
        raise ValueError("Invalid audit evaluation window")
    meta = json.loads(result.read_text(encoding="utf8"))
    if meta["status"] != "ok" or meta["index"] != sim["index"]:
        raise ValueError("Incomplete result or different time axis")
    root = result.parent / meta["artifact_dir"]
    artifact = json.loads((root / "schema.json").read_bytes())
    schema = artifact["series"]

    def series(name):
        keys = schema[name.replace(".", "_")]["keys"]
        values = np.memmap(root / (name + ".f32.bin"), "<f4", "r").reshape(steps, len(keys))
        if len(set(keys)) != len(keys):
            raise ValueError(f"Duplicate keys in {name}")
        return dict(zip(keys, values.T))

    mass = series("vent.mass_flow_rate")
    flux = series("humidity.flux")
    x = series("humidity.x")
    # Older outputs used the sensible default when the input omitted the key.
    moist = artifact.get("moist_enthalpy_enabled", sim.get("coupling", {}).get("moist_enthalpy_enabled", False))
    temperature = series("thermal.temperature") if moist else None
    # Surface nodes have a separate output series from zone air.
    surface_t = (series("thermal.temperature.layer")
                 if moist and meta.get("metrics", {}).get("surface_condensation") else {})
    heat = {}
    for kind in ("advection", "capacity", "conduction", "convection", "radiation",
                 "heat_generation", "solar_gain", "nocturnal_loss"):
        block = series("thermal.heat_rate." + kind)
        if heat.keys() & block.keys():
            raise ValueError("Ambiguous heat branch")
        heat.update(block)
    nodes = {n["key"]: n for n in model["nodes"]}
    for room in rooms:
        node = nodes[room]
        if not all(node.get(k) for k in ("calc_p", "calc_t", "calc_x")):
            raise ValueError(f"Not a free room node: {room}")
        if node.get("moisture_capacity", 0) or node["v"] <= 0:
            raise ValueError(f"Expected standard room air storage in {room}")
        air = np.zeros(steps)
        water = np.zeros(steps)
        energy = np.zeros(steps)
        for group in ("thermal_branches", "ventilation_branches"):
            for b in model[group]:
                src, dst, key = b["source"], b["target"], b["key"]
                sign = int(dst == room) - int(src == room)
                if not sign:
                    continue
                if group == "thermal_branches":
                    energy += sign * heat[key].astype(float)
                    if "moisture_conductance" in b:
                        if b.get("enable", True) is not True:
                            raise ValueError(f"Expected permanent moisture link: {key}")
                        other = src if sign > 0 else dst
                        water += b["moisture_conductance"] * (x[other].astype(float) - x[room])
                else:
                    m = sign * mass[key].astype(float)
                    air += m
                    water += sign * flux[key].astype(float)
                    if sign > 0:
                        generation = np.asarray(b.get("humidity_generation", 0)) * b.get("enable", True)
                        water += generation
                        # Injection is a separate target source even at zero/reverse flow.
                        # Room evaporation draws its energy from the room itself.
                        if moist and b.get("humidity_source_type") != "room_evaporation":
                            energy += generation * (2500800. + 1846. * temperature[room].astype(float))
                    # Advection heat is already signed for the receiving end.
                    energy += np.where(m > 0, heat["advection_" + key], 0)
        for event in meta.get("metrics", {}).get("room_condensation", []):
            if event["room"] == room:
                i = event["step"] - 1
                water[i] -= event["kg_s"]
                energy[i] += event["latent_W"]
                if moist:
                    energy[i] -= event["kg_s"] * (2500800. + 1846. * float(temperature[room][i]))
        for event in meta.get("metrics", {}).get("surface_condensation", []):
            if event["room"] == room:
                i = event["step"] - 1
                water[i] -= event["kg_s"]
                if moist:
                    energy[i] -= event["kg_s"] * (2500800. + 1846. * float(surface_t[event["surface"]][i]))
                # Surface (not room-air) receives the latent heat.
        # A cold-start window has the actual input X_n at its first hour.
        # For warmed-up windows the preceding serialized state is unchanged.
        if start == 0:
            # VertexProperties::current_x defaults to 0; readNodeSeries only
            # assigns it when x is present. For calc_x, the parser also accepts
            # a constant initial series and rejects a changing one.
            initial_x = np.asarray(node.get("x", 0.0), dtype=float)
            if initial_x.ndim == 1 and initial_x.size and np.all(initial_x == initial_x[0]):
                initial_x = initial_x[0]
            if initial_x.ndim != 0 or not np.isfinite(initial_x):
                raise ValueError(f"Invalid initial X for {room}")
            water[0] -= (float(x[room][0]) - float(initial_x)) * (1.2 * node["v"] / dt)
        water[1:] -= np.diff(x[room].astype(float)) * (1.2 * node["v"] / dt)
        balances = np.stack([energy, water, air])[:, start:]
        if not np.isfinite(balances).all():
            raise ValueError(f"Non-finite balance in {room}")
        yield room, balances


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("result", type=Path)
    parser.add_argument("--hour", type=int, default=2548, help="Zero-based evaluation hour")
    args = parser.parse_args()
    if args.hour < 0:
        parser.error("Evaluation hour must be nonnegative")
    with args.model.open(encoding="utf8") as f:
        data = json.load(f)
    print("room | max abs W, kg_water/s, kg_air/s | signed values at", args.hour)
    for name, values in audit(data, args.result):
        print(name, np.abs(values).max(axis=1), values[:, args.hour])
