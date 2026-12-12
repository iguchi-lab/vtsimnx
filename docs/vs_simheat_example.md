# 標準住宅の基本ケース（AC4台）と SimHeat 比較

この計算例を **標準住宅の基本ケース（AC4台）** として扱います。
ACは **LD・寝室・子供室1・子供室2に各1台** で、ケース識別子は `standard_house_ac4` です。

| ケース | 入力・識別 | 位置づけ |
|---|---|---|
| 標準住宅・基本ケース（AC4台） | [`engine/app/test_json/vs_simheat_8760.json`](../engine/app/test_json/vs_simheat_8760.json)、`standard_house_ac4` | 保存済み年間8760時間の基本入力。換気は固定流量で、窓・建具の圧力依存の隙間は含まない |
| 標準住宅・隙間追加ケース（AC4台） | `sim検討2/sim8760_001.ipynb` で入力作成、`隙間比較_003.ipynb` で集計 | Issue #33の対象。[元入力の特定・再現記録](records/gap_house_replay_2026-11-15.md)。基本JSONだけでは元の停止条件を再現できない |
| 全館空調・湿度方式の比較ケース | AC1台など、空調構成を変更した派生入力 | 過去の年間24条件の比較。AC4台の基本ケースの検証とは区別する |
| 単室・ideal_room_load | [`engine/app/test_json/ideal_room_load_single_room.json`](../engine/app/test_json/ideal_room_load_single_room.json) | 顕熱要求時のみ起動し、設定T/RHを維持する理想Qs/Qlを出力（電力は0）。湿度超過だけでは起動しない |

建物の部品は `vt.standard_house` にあります。気象は含めません。換気は `ventilation["24h"]`、空調は `aircon["ac4"]` を選んだあと差し替えできます。組み立て例は [`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) です。
保存済みJSONと、新しくPythonから作成した入力の同一性は、気象・スケジュール等も含めて確認してください。
入力を複製して別の正本を作らず、基本ファイルへの参照と変更条件を残します。

### 基本ケースの再実行・比較

リポジトリのルートで、ビルド済みsolverとengine依存ライブラリを用いて実行します。

```bash
python3 engine/tools/benchmark_standard_house.py \
  --solver engine/build/vtsimnx_solver \
  --output /tmp/standard-house-ac4
```

既定は年間8760時間です。`--hours 744` で1月、`--baseline-solver /path/to/previous_solver`
で旧版との比較もできます。出力の `summary.json` にはケース名、AC対象室、入力・solverのSHA-256、
完了時間数、反復数、計算時間、旧版との室温・換気量・顕熱の最大差を記録します。
基本ケースの結果を Issue #33 の元入力再現として扱わないよう、`issue33_original_replay: false` も記録します。

隙間などを変更した計算のレポートには、基本ケース名に加えて **変更内容、倍率、計算期間、入力ハッシュ** を記載してください。

> **使い方** — 最小の一室は [入力JSONの組み立て](ai_input_guide.md) と [クイックスタート](builder_input_quickstart.md)。この文書は大規模比較の組み立てです。住宅1棟を AI に書かせるときは、この層構造を真似て展開 JSON は書かないでください。[モデル作成を AI に頼むとき](ai_authoring.md)。

[`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) が、気象・壁・スケジュールを builder 入力へどう積むかの要約です。気象ファイルは同梱しません。HASP 形式のデータを利用者が用意し、`VTSIMNX_WEATHER_FILE` にパスを置きます。

---

### 1. 気象データの読み込み

1. 環境変数 `VTSIMNX_WEATHER_FILE` に用意したHASPファイルのパスを設定し、`vt.read_hasp(...)` で読み込む。
   - 読込列: `外気温`、`外気絶対湿度`、`直達日射量`、`水平面拡散日射量`、`夜間放射量`、`風向`、`風速`。地下温度は読込列ではなく後続の地盤計算で追加する。
   - `外気絶対湿度` は g/kg' であり、節点の `x` へは1000で除して渡す。日射・夜間放射は W/m²。
   - `read_hasp` は固定365日を読み、末尾1時間を先頭へ移して2026年1月1日0時～12月31日23時のindexを付ける。実年や時刻代表位置を自動判定するものではない。
   - Colabでは読込み前のセルで `import os` と `os.environ["VTSIMNX_WEATHER_FILE"] = "/content/drive/MyDrive/weather.has"` を設定する（実際のパスに置き換える）。
   - SimHeatとの比較では、同一の気象データを両方に使用する。

---

### 2. 日射・夜間放射の計算（solar/nocturnal）

1. `h = vt.standard_house` の方位・傾斜・庇を使う。立地は東京（`h.LAT_DEG=35.69`, `h.LON_DEG=139.76`）。
2. `solar = h.compute_solar(df_i["直達日射量"], df_i["水平面拡散日射量"])` で壁・屋根に加え、庇付き窓列も載せる。
   - LD南は東西 1.65×2.10 m の2窓を分けて計算し、面積加重ではなく平均を `日射熱取得量（LD_南面ガラス）` に戻す。
   - 子供室南は SimHeat 窓の日除け4面。日射熱取得率はレースより小さい SCR/SCC を使う。
3. `nocturnal = h.compute_nocturnal(df_i["夜間放射量"])`。

→ これらの列は `h.bind_surface_types(..., solar=solar, nocturnal=nocturnal)` に渡します。

---

### 3. 部屋の気積と材料・層（`room_volume`, `layers`, `surface`）

1. 各室の気積 [m³] を `room_volume` dict にまとめる。
   - 床下・小屋裏の**計算用気積**は、Sim/Heat 表6.3.3どおり水平接続面積×相当高さ（床下0.5 m、小屋裏0.9 m）。`h.rooms["default"]` がこの値。
   - 図面上の幾何学的気積は `h.GEOMETRIC_VOLUME` に参考値としてあり、換気・熱容量には使わない。
2. `vt.materials` を使って **層構成 `layers[...]`** を定義する（詳しくは `surface_usage.md` 参照）。
3. それらを元に、部位ごとの「表面カタログ」 `surface[...]` を構成する。
   - 例: 外壁一般部、熱橋部、外皮床、天井、屋根、間仕切り、建具、各窓（方位別）など。
   - 等級4の窓・外部ドアは Sim/Heat 入力U=4.65 から面間 `u_value`（約15.35）へ変換し、`alpha_i=4.4` / `alpha_o=20.3`（対流のみ）とする。

```python
import vtsimnx as vt
materials = vt.materials

layers = {
    "外壁_一般部": [
        {"key": "木片セメント板", **materials["木片セメント板"], "t": 0.015},
        # ...
    ],
    # ...
}

surface = {
    "E_外壁_一般部": {"part": "wall", "layers": layers["外壁_一般部"], "solar": solar["日射熱取得量（東面）"]},
    # 窓の u_value / SCR / SCC は現行サンプルの部位別設定を参照
    # ...
}
```

---

### 4. builder 入力 `input_data` の構成

サンプルでは、次のような dict を組み立てて `vt.run_calc(base_url, input_data, ...)` に渡しています。

```python
input_data = {
    "simulation": {...},
    "nodes": [...],
    "ventilation_branches": [...],
    "surfaces": [...],
    "aircon": [...],
    "heat_source": [...],
}
```

#### 4.1 `simulation`

```python
input_data["simulation"] = {
    "index": df_i.index,  # 1/1〜。DatetimeIndex のままでよい
    "warmup": {"start": h.WARMUP_START},  # 12/15 から助走し、結果は 1/1 から
    "tolerance": {
        "ventilation": 1e-6,
        "thermal": 1e-6,
        "convergence": 1e-6,
    },
}
```

`warmup` は典型年の末尾（12/15〜）を前年として建物側の積分に付ける。地盤温度の `ground_temperature_by_depth(..., spinup=True)` とは別で、土壌の助走を建物期間の延長には使わない。結果の DataFrame は評価期間（元の `index`）に揃う。

#### 4.2 `nodes`

```python
input_data["nodes"] = [
    {"key": "外部",      "t": df_i["外気温"]},
    {"key": "地下1m",    "t": df_i["地下1m温度"]},
    {"key": "床下",      "calc_t": True, "thermal_mass": room_volume["床下"] * 12.6 * 1000},
    {"key": "和室",      "calc_t": True, "thermal_mass": room_volume["和室"] * 12.6 * 1000},
    # ... 各室・小屋裏・階間など
]
```

- 室ノードには `thermal_mass` で空気＋内装等の総熱容量を与えています。上記は熱計算部分の抜粋であり、現行サンプルは `v`、`calc_x`、`moisture_capacity` と単位も指定します。付加湿気容量の既定単位は J/(kg/kg')で、kg/(kg/kg)とは異なります。
- 温度を未知数とするノードは `calc_t: True`。

#### 4.3 `ventilation_branches`

- 24時間換気: 外部→室→ホール→外部、などの鎖を `vol` [m³/s] で指定。
- 室間換気: LD↔台所、ホール↔2階ホール など。
- 局所換気: `vol: vt.schedule.vol["LD"]` のように **スケジュール換気量**を直接指定。
- 床下・小屋裏換気: `vol: room_volume[...] * 5.0 / 3600` のように換気回数から換算。

この例の換気経路は、換気を修正した Sim/Heat（simheat2）の個別空調ケースに対応する。
局所換気では、浴室の運転時に「外部 → ホール → 洗面所 → 浴室 → 外部」、1階トイレの運転時に
「外部 → ホール → 1階トイレ → 外部」の経路を使う。各経路の全区間に同じ時刻別風量を与える。
浴室は最大100 m³/hで年間1,323時間、1階トイレは最大6 m³/hで年間3,901時間運転する。
2階トイレは「2階ホール → 2階トイレ → 外部」の経路で40 m³/hの常時換気を行う。

1階の24時間換気は、合計80 m³/hの給気をホールから屋外へ直接、洗面所経由、1階トイレ経由の3経路に等分する。
Sim/Heat入力では各26.67 m³/h、標準住宅では各80/3 m³/hとして、ホールの給排気合計を80 m³/hにそろえる。
床下・小屋裏の換気量は計算用気積と5回/hから求めるため、接続面積の丸めに応じて微小な差が生じる。

#### 4.4 `surfaces`

- `surface_usage.md` で説明したパターンを、SimHeat モデルの実寸・開口寸法に合わせて適用しています。
- 例: 和室の南外壁・窓・床・天井・間仕切りなどをすべて `surfaces` に列挙。

#### 4.5 `aircon` / `heat_source`

- エアコン: `vt.schedule.ac_mode` / `pre_tmp` などのスケジュールを用いて、個別空調を再現。
- 発熱: `vt.schedule.sensible_heat` を元に、室ごとの内部発熱プロファイルを `heat_source` に設定。

（具体的な JSON 形は API 側 `builder_json.md` と `schedule_usage.md` を参照してください。）

---

### 5. 実行と結果取得（`run_calc`）

最後に API ベースURLを設定して、次のように呼び出します。

```python
import os

base_url = os.environ["VTSIMNX_API_URL"]
result = vt.run_calc(base_url, input_data)
print(result.log)
```

`result` からは `get_series_df(...)` で全 series を取得できます。
現行サンプルでは、`schema` の全系列（`vent_*`, `thermal_*`, `humidity_*`, `concentration_*`, `aircon_*`）をまとめて取得しています。

> `examples/vs_simheat_sample.py` は Colab 由来コード（`!pip`、`google.colab` 依存部分）を含むため、
> ローカル実行時は環境に合わせて読み替えてください。

#### 5.1 ローカルで実行する場合

- APIサーバーを先に起動する（`engine/RUN_FASTAPI.md`）。
- `VTSIMNX_API_URL` を環境変数で設定する。
- Colab 専用部分（`!pip`、`google.colab`）を削除または置き換える。

#### 5.2 Colabで実行する場合

- `!pip` / `google.colab` 部分をそのまま利用可能です。
- API URL の取得方法だけ環境に合わせて統一してください。

---

### 6. 比較前に補正・確認する点

サンプルは検証済みの基準解ではない。地盤の `solar_horizontal` には、法線面直達と水平面拡散の和ではなく、すでに計算した `solar['日射熱取得量（水平上向き）']`（水平面への投影）を渡す。

また、表面の層順、窓の全体Uと面間 `u_value` の関係、ガラスの `SCR/SCC` と受熱面吸収率、付加湿気容量の展開を両ソフトで合わせる。熱容量12.6 kJ/(m³·K)等はこの比較モデルの仮定であり、空気のみの物性値ではない。外皮天井は小屋裏→居室の接続に合わせ、グラスウール 171 mm → せっこうボードの順である。床下・小屋裏換気（5.0回/h）は計算用気積に追随する。

### 7. 実行時の確認ポイント

- 最初に `request_output_path` を有効化して、送信JSONを保存する。
- `result.log` を確認し、失敗時は `input_data` の参照関係（`nodes` と `source/target`）を点検する。
- まず短い期間（例: 24時間）で通し、次に8760時間へ拡張する。期間を変える際は、気象・日射・発熱・空調等の全配列を同じ範囲に切り出す。
- 気象、境界条件、初期値、助走、時間刻み、制御を統一してから、温湿度・ピーク時刻・期間電力量の差を評価する。他ソフトとの一致は実測妥当性の証明とは区別する。

---

### 8. このドキュメントの対象範囲

このドキュメントはあくまで「**大規模ケースの入力をどう組み立てているか**」を俯瞰するためのものです。

- 日射 / 夜間放射の詳細: `solar_usage.md`, `archenv_comfort_nocturnal_wind_usage.md`
- スケジュール（空調・換気・発熱）: `schedule_usage.md`
- surface / materials / layers: `surface_usage.md`
- 利用者向けの入力組み立て導線: `builder_input_quickstart.md`, `node_branch_schema.md`
- builder・API 側の厳密 JSON 仕様: `engine/docs/builder_json.md`


### 等級5・6・7の自然室温モデル

等級4は従来の `default`、等級5・6・7は `grade5`、`grade6`、`grade7` を指定します。
室・日除け・換気・発熱は共通です。日射と夜間放射を計算したあと、3つの外皮カタログに同じ等級名を渡します。

```python
h = vt.standard_house
grade = "grade6"
catalog = h.bind_surface_types(h.surface_types[grade], h.layers[grade], solar=solar, nocturnal=nocturnal)
input_data["surfaces"] = h.compose_surfaces(h.surface_rows[grade], catalog)
```

各等級のSimHeat自然室温ケースの部位表・組合せ表から、床・外壁・断熱天井・小屋間仕切壁の材料、
厚さ、断面面積比、17窓と外部ドアの面積・熱性能、窓の日射係数を設定しています。
屋根・小屋裏の外界側、地盤は標準住宅の共通仕様です。
年間比較では空調を設定せず、12月15～31日の408時間を入力の先頭に加え、評価時に助走期間を除きます。

### 単室 ideal_room_load の照合

標準住宅AC4台とは別に、理想室負荷の起動判定とQs/Qlを単室で固定確認するケースがある。
入力は [`engine/app/test_json/ideal_room_load_single_room.json`](../engine/app/test_json/ideal_room_load_single_room.json)。
`control_mode="ideal_room_load"` とし、外気が涼しい高湿度時間は停止、暑い時間は設定T/RHを維持する理想負荷を出力する（電力は0）。
湿度超過だけでは起動しない。再起動ヒステリシス床は通常機種と同じ既定 0.01 K を使う。詳細は [室温・室湿度の制御モード](aircon_room_humidity_modes.md#理想室負荷モード-ideal_room_load) を参照。

