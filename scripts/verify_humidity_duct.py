"""Run #999 from the repository root with PYTHONPATH=.:engine.

Use --fixed for the 24 C reference. The initial 200 hours include the
history leading to failures at indices 91, 95 and 30 (30, 40 and 60%).
"""
import argparse
import copy
import json
import subprocess
import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import examples.standard_house_05p as house
import vtsimnx as vt
from app.builder import build_config
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa as svp


def weather():  # 合成気象（乱数の種は固定）
    ix = pd.date_range("2025-01-01", periods=8760, freq="h")
    r = np.random.default_rng(1)
    d, h, w = ix.dayofyear.to_numpy(), ix.hour.to_numpy(), 2*np.pi
    syn = pd.Series(np.repeat(r.normal(0, 2.2, 366), 24)[:8760]).rolling(24, min_periods=1).mean().to_numpy()
    t = 16.5 + 10.8*np.cos((d-215)/365*w) + 3.6*np.cos((h-14)/24*w) + syn
    rh = np.clip(64 + 13*np.cos((d-205)/365*w) - 13*np.cos((h-14)/24*w) + r.normal(0, 5, 8760), 25, 97)
    pv, la = svp(t)*rh/100, np.radians(35.7)
    dec = np.radians(23.45)*np.sin((d+284)/365*w)
    sh = np.maximum(np.sin(la)*np.sin(dec) + np.cos(la)*np.cos(dec)*np.cos((h-12)/12*np.pi), 0)
    c = np.repeat(r.uniform(0, 1, 366), 24)[:8760]
    n = 5.67e-8*(273.15+t)**4*np.maximum(0, .51-.066*np.sqrt(pv/100))*(1-.8*c)
    return pd.DataFrame({"外気温": t, "外気絶対湿度": 622*pv/(101325-pv), "直達日射量": 850*(1-c)*(sh > .05),
        "水平面拡散日射量": (90+230*c)*sh, "夜間放射量": n, "風速": r.gamma(2.5, 1.1, 8760),
        "風向": r.integers(1, 17, 8760)}, index=ix)

def cut(o, a, b):  # 助走込み9168時刻から [a, b) を切り出す
    if isinstance(o, list):
        return o[a:b] if len(o) == 9168 else [cut(x, a, b) for x in o]
    return {k: cut(v, a, b) for k, v in o.items()} if isinstance(o, dict) else o


def model(fixed):
    gains = vt.standard_house.internal_gains
    with patch.object(vt, "read_hasp", return_value=weather()), patch.object(
        vt.standard_house, "internal_gains", lambda: gains(fixed=fixed)
    ):
        raw = house.build_input_data(Path("Tokyo"))
    raw["simulation"]["index"].update(start="2025-01-01 00:00:00", end="2025-12-31 23:00:00")
    data = cut(build_config(raw, output_path=None), 5300, 5500)
    data["simulation"]["index"]["length"] = 200
    data["simulation"].pop("warmup", None)
    data["simulation"].setdefault("coupling", {})["moist_enthalpy_enabled"] = True
    assert bool(data.get("occupants")) != fixed
    return data


def run(solver, data, capacity):
    unit, = [n for n in data["nodes"] if n.get("type") == "aircon"]
    unit.update(control_mode="humidity_priority", pre_rh=55.)
    for group in ("Q", "P", "V_inner", "P_fan"):
        for values in unit["ac_spec"].get(group, {}).values():
            if isinstance(values, dict):
                values.update({k: x * (capacity / 100) for k, x in values.items()})
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "in.json", Path(tmp) / "out.json"
        source.write_text(json.dumps(data), encoding="utf-8")
        subprocess.run([solver, source, output], cwd=tmp, check=True)
        result = json.loads(output.read_text(encoding="utf-8"))
        assert result["status"] == "ok", result.get("error")
        assert result["metrics"]["solve_timesteps"] == 200
        print(capacity, result["metrics"]["outer_iterations"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solver", type=Path, default=Path("engine/build/vtsimnx_solver"))
    parser.add_argument("--fixed", action="store_true")
    args = parser.parse_args()
    base = model(args.fixed)
    for percent in (30, 40, 50, 60, 80, 100):
        run(args.solver.resolve(), copy.deepcopy(base), percent)
