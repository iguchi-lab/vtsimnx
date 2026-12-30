"""Annual synthetic-weather regressions for #1018 and #1019.

From the repository root: PYTHONPATH=.:engine python -m scripts.verify_humidity_annual
Select a subset with --house ac4 or --house duct. The full run includes
the fixed-gains controls, notably the identical-input regression in #1019.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import numpy as np

import examples.standard_house_05p as duct
import examples.vs_simheat_sample as ac4
import vtsimnx as vt
from app.builder import build_config
from scripts.audit_standard_rooms import ROOMS, audit
from scripts.verify_humidity_duct import weather
from vtsimnx.utils.jsonable import to_jsonable


def model(house, fixed):
    gains = vt.standard_house.internal_gains
    with patch.object(vt, "read_hasp", return_value=weather()), patch.object(
        vt.standard_house, "internal_gains", lambda: gains(fixed=fixed)
    ):
        raw = to_jsonable(house.build_input_data(Path("synthetic")))
    raw["simulation"]["index"].update(start="2025-01-01 00:00:00", end="2025-12-31 23:00:00")
    raw["simulation"].setdefault("coupling", {})["moisture_enabled"] = True
    for unit in raw["aircon"]:
        unit["control_mode"] = "humidity_priority" if house is ac4 else "temperature_humidity"
        if house is ac4:
            unit["ac_spec"]["latent_method"] = "ideal_coil"
    return raw


def check(data, output):
    meta = json.loads(output.read_bytes())
    assert meta["status"] == "ok", meta.get("error")
    assert meta["metrics"]["solve_timesteps"] == 9168
    rooms = [n["key"] for n in data["nodes"] if n.get("v", 0) > 0
             and all(n.get(k) for k in ("calc_p", "calc_t", "calc_x"))]
    if not data["simulation"]["calc_flag"]["p"]:
        rooms = ROOMS
    else:
        assert len(rooms) == 13
    peak = np.max([np.abs(v).max(axis=1) for _, v in audit(data, output, rooms)], axis=0)
    assert np.all(peak <= [.01, 1e-8, 1e-6]), peak
    root = output.parent / meta["artifact_dir"]
    schema = json.loads((root / "schema.json").read_bytes())["series"]

    def read(field, key):
        keys = schema[field.replace(".", "_")]["keys"]
        values = np.memmap(root / (field + ".f32.bin"), "<f4", "r").reshape(9168, len(keys))
        series = values[408:, keys.index(key)].astype(float)
        assert np.isfinite(series).all()
        return series

    moist = data["simulation"]["coupling"]["moist_enthalpy_enabled"]
    coil_error = 0.
    for unit in (n for n in data["nodes"] if n["type"] == "aircon"):
        key = unit["key"]
        edge, = [e for e in schema["vent_mass_flow_rate"]["keys"] if e.endswith("->" + key)]
        inlet = edge.split("->")[0]
        mass = abs(read("vent.mass_flow_rate", edge))
        tin, tout = (read("thermal.temperature", k) for k in (inlet, key))
        xin, xout = (read("humidity.x", k) for k in (inlet, key))
        op = read("aircon.operating_mode", key)
        q = read("aircon.sensible_heat", key) + read("aircon.latent_heat", key)
        reheat = read("aircon.reheat", key)
        assert np.isin(op, (0, 1, 2)).all()
        assert np.all((q + reheat)[op == 0] == 0)
        for code, mode in enumerate(("heating", "cooling"), 1):
            rating = unit["ac_spec"]["Q"][mode]
            limit = 1000 * rating.get("max", rating["rtd"])
            assert np.all(q[op == code] <= limit + .001), (key, mode)
        cooling = op == 2
        if unit["control_mode"] == "humidity_priority":
            room = read("thermal.temperature", unit["set_node"])
            floor = np.asarray(unit["pre_temp"])[408:] - unit.get("max_overcooling", 2.)
            assert np.all(room[cooling] >= floor[cooling] - .001), key
            assert np.all(reheat[cooling] == 0)
        # Net air-side cooling equals gross coil duty less reheat.
        delta = 1006 * (tin - tout)
        # The four direct-return units use enthalpy even for sensible room transport.
        if moist or unit["control_mode"] == "humidity_priority":
            delta += (2500800 + 1846*tin)*xin - (2500800 + 1846*tout)*xout
        else:
            coil_t = tout - np.divide(reheat, 1006*mass, out=np.zeros_like(mass), where=mass > 0)
            delta += (2500800 - 2366.8*coil_t) * (xin - xout)
        error = abs(mass * delta + reheat - q)
        coil_error = max(coil_error, error[cooling].max(initial=0))
    assert coil_error <= .1, coil_error
    return [*peak.tolist(), float(coil_error)]


def run(raw, solver, rh, moist):
    raw["simulation"]["coupling"]["moist_enthalpy_enabled"] = moist
    for unit in raw["aircon"]:
        unit["pre_rh"] = float(rh)
    data = build_config(raw, output_path=None)
    with tempfile.TemporaryDirectory() as tmp:
        src, out = Path(tmp) / "in.json", Path(tmp) / "out.json"
        src.write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([solver, src, out], cwd=tmp, check=True)
        print(check(data, out), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, default=Path("engine/build/vtsimnx_solver"))
    parser.add_argument("--house", choices=("ac4", "duct"))
    args = parser.parse_args()
    for name, house in (("ac4", ac4), ("duct", duct)):
        if args.house and name != args.house:
            continue
        for fixed in (False, True):
            raw = model(house, fixed)
            for moist in (False, True):
                levels = ((60 if moist or house is duct else 55),) if fixed else (50, 55, 60)
                for rh in levels:
                    print(name, fixed, moist, rh, flush=True)
                    run(raw, args.solver.resolve(), rh, moist)


if __name__ == "__main__":
    main()
