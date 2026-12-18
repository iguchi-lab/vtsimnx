"""東京標準住宅の全館空調・全熱交換換気（⑤P、UA 0.45、ηAC 1.0、C 0.59）。"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

import pandas as pd

import vtsimnx as vt
from vtsimnx.archenv.solar_gain import eta
from vtsimnx.models.standard_house.geometry import (
    LD_SOUTH_SOLAR_KEY, LD_SOUTH_SPLIT, SHADE_POLYS, SHADED_WINDOWS,
)
from vtsimnx.utils.jsonable import to_jsonable

house = vt.standard_house


def facade_pressures(weather):
    """北を16、東を4とする16方位。正面の0.8から背面の−0.8まで線形に変化。"""
    def cp(direction, face):
        distance = abs(direction - face)
        return (4 - min(distance, 16 - distance)) / 5

    directions = range(1, 17)
    table = pd.DataFrame({
        face + "面": [cp(i, normal) for i in directions]
        for face, normal in zip("東南西北", (4, 8, 12, 16))
    }, index=directions)
    return house.facade_pressures(weather, table)


def envelope(weather):
    layers = house.layers["foundation6"]
    types = house.surface_types["foundation6"]
    rows = house.surface_rows["foundation6"]
    layers["基礎外壁"][-1]["t"] = 0.130
    walls = [row for row in rows if row["surface"].endswith("_基礎外壁")]
    area = sum(row["area"] for row in walls)
    for row in walls:
        row["area"] *= 35.49 * 0.4 / area

    # LD南窓だけにバルコニーの影を反映する。窓上端から0.48 m、出幅0.91 m。
    balcony = {}
    for _, key in LD_SOUTH_SPLIT:
        balcony[key] = [[(x, 0.48, 0.91 if z else 0) for x, _, z in SHADE_POLYS[key][0]]]
    dni, dhi = weather["直達日射量"], weather["水平面拡散日射量"]
    solar = house.compute_solar(dni, dhi, windows={})
    key = LD_SOUTH_SOLAR_KEY
    solar[key] = house.compute_solar(
        dni, dhi, windows={key: SHADED_WINDOWS[key]}, shade_polys=balcony,
    )[key]
    reference = house.surface_types["foundation7"]
    for name, item in types.items():
        if item["part"] != "glass":
            continue
        item["u_value"] = house.face_to_face_u(1.70)
        # 参照窓の垂直入射日射熱取得率0.24と未丸めηACを使って比例調整する。
        glass = reference[name]
        scale = 0.24 / (eta(1.0) * (glass["SCR"] + glass["SCC"]))
        for field in ("SCR", "SCC"):
            item[field] = glass[field] * scale * (1.0 / 0.9863034980624327)
        if item["solar_key"] != key:
            face = next(f for f in "南北東西" if f"{f}面" in item["solar_key"])
            item["solar_key"] = f"日射熱取得量（{face}面ガラス）"
    night = house.compute_nocturnal(weather["夜間放射量"])
    bound = house.bind_surface_types(types, layers, solar=solar, nocturnal=night)
    return house.compose_surfaces(rows, bound), solar["日射熱取得量（水平上向き）"]


def ventilation(nodes, *, gap_scale=1):
    # 第3種換気用の給気口と排気ファンを除く。実開口・隙間・空調ダクトは残す。
    remove = {"南->和室", "北->台所", "南->LD", "北->クローゼット", "南->寝室",
              "南->子供室1", "南->子供室2", "1階トイレ->北", "2階トイレ->北"}
    branches = [b for b in house.gap_network(gap_scale, central_air=True) if b["key"] not in remove]
    units = []
    floors = [
        ({"和室": 1, "台所": 1, "LD": 2}, ["ホール", "洗面所", "1階トイレ"]),
        ({"クローゼット": 1, "寝室": 1, "子供室1": 1, "子供室2": 1}, ["2階トイレ", "2階ホール"]),
    ]
    for i, (supply, returns) in enumerate(floors, 1):
        name = f"ERV{i}"
        sa, ra = name + "_SA", name + "_RA"
        for key in (sa, ra):
            nodes.append(dict(key=key, calc_p=True, calc_t=True, calc_x=True))
        units.append(dict(
            key=name, oa="北", ea="北", sa=sa, ra=ra, recovery="total",
            eta_t=0.74, eta_x=0.65, area=0.05, k_total=1,
            supply=dict(p_max=200, p1=77, q1=80/3600, q_max=103/3600),
            exhaust=dict(p_max=165, p1=37, q1=80/3600, q_max=95/3600),
        ))
        for room, weight in supply.items():
            branches.append(dict(key=f"{sa}->{room}", type="pressure_loss",
                                 area=0.0004907860934236267 * weight, k_total=1.0))
        for room in returns:
            branches.append(dict(key=f"{room}->{ra}", type="pressure_loss",
                                 area=0.0028343855974803174 / len(returns), k_total=1.0))
    return branches, units


def build_input_data(weather_file: Path, *, gap_scale=1) -> dict:
    weather = vt.read_hasp(weather_file)
    if len(weather) != 8760:
        raise ValueError("1時間ごとの平年8760時間のHASP気象データを指定してください。")
    weather.index = weather.index.as_unit("ns")
    surfaces, horizontal = envelope(weather)
    outdoor = weather["外気温"]
    nodes = house.gap_nodes(outdoor, weather["外気絶対湿度"] / 1000,
                            facade_pressures(weather), central_air=True)
    ground = vt.ground_temperature_by_depth(
        depth_m=1.0, t_out=outdoor, solar_horizontal=horizontal,
        nocturnal_horizontal=weather["夜間放射量"], deep_layer_depth_m=10.0,
        deep_layer_temp_c=10.0, thermal_conductivity_w_mk=1.5,
        volumetric_heat_capacity_j_m3k=2.2e6, solar_to_surface_temp_coeff=0.003,
        nocturnal_to_surface_temp_coeff=0.003, spinup=True,
    )
    nodes.append({"key": "地下1m", "t": ground})
    branches, units = ventilation(nodes, gap_scale=gap_scale)
    return to_jsonable({
        "simulation": {
            "index": {"start": "2026-01-01 00:00:00", "end": "2026-12-31 23:00:00",
                      "timestep": 3600, "length": 8760},
            "warmup": {"start": "12-15"},
            "tolerance": {"ventilation": 5e-7, "thermal": 1e-3, "convergence": 1e-3},
            "log": {"verbosity": 0},
        },
        "nodes": nodes, "surfaces": surfaces,
        "heat_source": house.heat_source["default"],
        "humidity_source": house.humidity_source["default"],
        "aircon": house.central_aircon(),
        "ventilation_branches": branches, "heat_recovery_vent": units,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weather", type=Path, help="東京 36301120_SE.has")
    parser.add_argument("--output", type=Path, help="入力configをJSONで保存")
    parser.add_argument("--run", action="store_true", help="APIへ1回送信")
    parser.add_argument("--thermal-solver", choices=("direct", "condensed"),
                        help="熱の解法。省略時は規模と壁体層の割合から自動選択")
    args = parser.parse_args()
    config = build_input_data(args.weather)
    if args.thermal_solver:
        config["simulation"]["thermal_solver"] = args.thermal_solver
    print({k: len(config[k]) for k in ("nodes", "surfaces", "ventilation_branches")})
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(config, f, ensure_ascii=False, allow_nan=False)
    if args.run:
        result = vt.run_calc(os.getenv("VTSIMNX_API_URL", "http://127.0.0.1:8000"), config)
        print(result.log)


if __name__ == "__main__":
    main()
