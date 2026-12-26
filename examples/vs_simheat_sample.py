"""標準住宅の基本ケース（個別空調4台、固定流量の換気）。``vt.standard_house`` の部品を選んで組み立てる。

気象データは同梱していない。利用条件を確認した HASP 形式のファイルを用意する。

    python examples/vs_simheat_sample.py weather.has --output house_ac4.json      # 入力を保存するだけ
    python examples/vs_simheat_sample.py weather.has --run --results results_ac4  # 計算して CSV に保存

考え方は docs/vs_simheat_example.md を参照。
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import vtsimnx as vt
from vtsimnx.utils.jsonable import to_jsonable

# 結果として保存する系列。全系列の名前は docs/specification/13_output.md にある。
SERIES = (
    "thermal_temperature",
    "humidity_x",
    "aircon_sensible_heat",
    "aircon_latent_heat",
    "aircon_power",
    "aircon_temperature_unmet",
)


def build_input_data(weather_file: str | Path) -> dict[str, Any]:
    h = vt.standard_house
    weather = vt.read_hasp(weather_file)

    # 日射・夜間放射。建物側の方位・傾斜・庇は standard_house の部品が持つ。
    solar = h.compute_solar(weather["直達日射量"], weather["水平面拡散日射量"])
    nocturnal = h.compute_nocturnal(weather["夜間放射量"])

    # 地盤温度。solar_horizontal には水平面への投影（水平面全天日射量）を渡す。
    ground = vt.ground_temperature_by_depth(
        depth_m=1.0,
        t_out=weather["外気温"],
        solar_horizontal=solar["日射熱取得量（水平上向き）"],
        nocturnal_horizontal=weather["夜間放射量"],
        deep_layer_depth_m=10.0,
        deep_layer_temp_c=10.0,
        thermal_conductivity_w_mk=1.5,
        volumetric_heat_capacity_j_m3k=2.2e6,
        solar_to_surface_temp_coeff=0.003,
        nocturnal_to_surface_temp_coeff=0.003,
        spinup=True,
    )

    # 部品は h.available() で一覧できる。取り出したリストは編集して差し替えてよい。
    surface = h.bind_surface_types(
        h.surface_types["default"], h.layers["default"], solar=solar, nocturnal=nocturnal
    )
    return {
        "simulation": {
            "index": {
                "start": str(weather.index[0]),
                "end": str(weather.index[-1]),
                "timestep": 3600,
                "length": len(weather),
            },
            "warmup": {"start": h.WARMUP_START},  # 12/15 から助走し、結果は 1/1 から
            "log": {"verbosity": 0},
        },
        "nodes": [
            {"key": "外部", "t": weather["外気温"], "x": weather["外気絶対湿度"] / 1000},  # g/kg' → kg/kg'
            {"key": "地下1m", "t": ground},
            *h.room_nodes(h.rooms["default"]),
        ],
        "ventilation_branches": h.ventilation["24h"],
        "surfaces": h.compose_surfaces(h.surface_rows["default"], surface),
        "heat_source": h.heat_source["default"],
        "humidity_source": h.humidity_source["default"],
        "aircon": h.aircon["ac4"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="標準住宅の基本ケース（個別空調4台）")
    parser.add_argument("weather", nargs="?", default=os.getenv("VTSIMNX_WEATHER_FILE"),
                        help="HASP 気象ファイル。省略時は環境変数 VTSIMNX_WEATHER_FILE")
    parser.add_argument("--output", type=Path, help="入力を JSON で保存（既存ファイルは上書きしない）")
    parser.add_argument("--run", action="store_true", help="API へ送って計算する")
    parser.add_argument("--results", type=Path, help="--run の結果を CSV で保存するフォルダ")
    args = parser.parse_args()
    if not args.weather:
        parser.error("HASP 気象ファイルを引数か VTSIMNX_WEATHER_FILE で指定してください。")

    input_data = build_input_data(args.weather)
    print({k: len(input_data[k]) for k in ("nodes", "surfaces", "ventilation_branches", "aircon")})
    if args.output:
        with args.output.open("x", encoding="utf-8") as f:
            json.dump(to_jsonable(input_data), f, ensure_ascii=False, allow_nan=False)
    if not args.run:
        return

    base_url = os.getenv("VTSIMNX_API_URL", "http://127.0.0.1:8000")
    result = vt.run_calc(base_url, input_data, raise_on_error=True)
    series = {name: result.get_series_df(name) for name in SERIES}
    if args.results:
        args.results.mkdir(parents=True, exist_ok=True)
        for name, frame in series.items():
            frame.to_csv(args.results / f"{name}.csv", encoding="utf-8-sig")
    print("年間消費電力量 [kWh]")
    print((series["aircon_power"].sum() / 1000).round(1).to_string())
    print("室温の年平均 [℃]")
    print(series["thermal_temperature"][["LD", "寝室", "子供室1", "子供室2"]].mean().round(2).to_string())


if __name__ == "__main__":
    main()
