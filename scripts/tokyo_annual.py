"""Prepare Tokyo 2025 forcing from local Meteostat and Open-Meteo ERA5 files."""
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

import vtsimnx as vt
from app.builder import build_config
from examples import standard_house_05p as house
from vtsimnx.archenv.archenv import saturation_vapor_pressure_pa
from vtsimnx.utils.jsonable import to_jsonable


def weather():
    index = pd.date_range("2025-01-01", periods=8760, freq="h")
    obs = pd.concat([pd.read_csv(f"{y}.gz") for y in (2024, 2025)], ignore_index=True)
    obs.index = pd.to_datetime(obs[["year", "month", "day", "hour"]]) + pd.Timedelta(hours=9)
    obs = obs.loc[index]
    for k in ("temp", "rhum", "wspd", "wdir"):
        print(k, obs[k + "_source"].value_counts().to_dict())
    era = json.loads(Path("solar25.json").read_text())
    rad = pd.DataFrame(era["hourly"])
    rad.index = pd.to_datetime(rad.time)
    if not rad.index.equals(index) or era["utc_offset_seconds"] != 32400:
        raise ValueError("Expected JST, 2025")
    t = obs.temp.to_numpy()
    pv = saturation_vapor_pressure_pa(t) * obs.rhum.to_numpy() / 100
    # Brunt-type clear-sky emissivity (vapour pressure in hPa), cloud correction.
    night = 5.670374419e-8 * (273.15 + t)**4 * np.maximum(0, .51 - .066*np.sqrt(pv/100))
    frame = pd.DataFrame({
        "外気温": t, "外気絶対湿度": 622 * pv / (101325 - pv),
        "直達日射量": rad.direct_normal_irradiance, "水平面拡散日射量": rad.diffuse_radiation,
        "夜間放射量": night * (1 - .8 * rad.cloud_cover / 100),
        "風速": obs.wspd / 3.6, "風向": np.floor(obs.wdir / 22.5 + .5) % 16,
    }, index=index)
    if not np.isfinite(frame.values).all():
        raise ValueError("Incomplete weather")
    frame["風向"] = frame["風向"].replace(0, 16).astype(int)
    return frame


def prepare(kind):
    w = weather()
    with patch.object(vt, "read_hasp", return_value=w.copy()):
        raw = house.build_input_data(Path("Tokyo"))
    raw["simulation"]["index"].update(start="2025-01-01 00:00:00", end="2025-12-31 23:00:00")
    if kind == "ac4":
        h = vt.standard_house
        ground = [n for n in raw["nodes"] if n["key"] == "地下1m"]
        raw["nodes"] = to_jsonable(h.gap_nodes(w["外気温"], w["外気絶対湿度"]/1000,
                                               house.facade_pressures(w), central_air=False)) + ground
        raw["ventilation_branches"] = to_jsonable(h.gap_network(1, central_air=False))
        raw["heat_recovery_vent"] = []
        raw["aircon"] = to_jsonable(h.aircon["ac4"])
    elif kind != "05p":
        raise ValueError(kind)
    model = build_config(raw, output_path=None)
    for suffix in ("", "-tight"):
        if suffix:
            model["simulation"]["tolerance"].update(thermal=1e-5, convergence=1e-5)
        Path(kind + suffix + ".json").write_text(json.dumps(model, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    prepare(sys.argv[1])
