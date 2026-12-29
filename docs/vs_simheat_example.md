# 標準住宅の計算例と SimHeat 比較

標準住宅の部品は `vt.standard_house` にあります。気象は含めません。部品を選んで組み立てたモデルを、次の例として用意しています。

| 例 | 内容 | 入力の作り方 |
|---|---|---|
| 基本ケース（AC4台） | 床断熱・等級4、固定流量の換気、内部発熱・発湿あり。空調は LD・寝室・子供室1・子供室2 に各1台（LD と子供室1が `RAC`、寝室と子供室2が `CRIEPI`） | [`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) |
| 全館空調＋全熱交換換気（⑤P） | 基礎断熱・UA 0.45、風圧と隙間、ダクト式の空調1台、各階の全熱交換器 | [`examples/standard_house_05p.py`](../examples/standard_house_05p.py) |
| 基礎断熱の等級4〜7 × 隙間倍率 | 自然室温または全館空調。換気は風圧・隙間・排気ファンから解く | [ノートブック](../tutorials/standard_house_foundation.ipynb) |
| 外皮性能（UA・ηAC・ηAH） | 気象と計算サーバーが不要 | [ノートブック](../tutorials/standard_house_envelope_rating.ipynb)、[解説](envelope_rating.md) |
| 室間開口の感度（72時間、合成気象） | 1条件だけを変えて比べる手順 | [`standard_house_opening_sensitivity.py`](../examples/ai_input/standard_house_opening_sensitivity.py)、[解説](ai_authoring.md#6-標準住宅の変更を一条件に限定して比較する) |

換気は `ventilation["24h"]`、空調は `aircon["ac4"]` を選んだあと、リストを編集して差し替えます。

## 保存済みの年間入力との違い

[`engine/app/test_json/vs_simheat_8760.json.gz`](../engine/app/test_json/vs_simheat_8760.json.gz)（識別子 `standard_house_ac4`）は、ソルバの版どうしを比べるために保存している**旧い年間入力**です。面の数（183）と空調の台数は基本ケースと同じですが、次の点が違うので、室温や電力量を `vs_simheat_sample.py` の結果と比べることはできません。標準住宅の計算例として使う場合は、`vs_simheat_sample.py` で入力を作ってください。

| 項目 | 保存済みの年間入力 | `vt.standard_house` の基本ケース |
|---|---|---|
| 湿度 | 計算しない | 計算する（建材の湿気容量を含む） |
| 内部発熱・発湿 | なし | あり |
| 床下・小屋裏の換気 | なし（換気の指定は17件） | 5回/h（同21件） |
| 地盤 | 厚さ1 m×10層の下に10℃一定 | 地下1 m の温度を気象から計算して与える |
| 面の層構成・日射 | 旧い設定 | 部品カタログの現在の値（等級4） |
| 空調機 | 4台とも `CRIEPI` | `RAC` 2台、`CRIEPI` 2台 |
| 床下・小屋裏の熱容量、浴室の換気量 | 旧い設定 | Sim/Heat の設定に合わせた値 |
| 助走 | なし | 12月15日から |

隙間を追加した旧ケース（Issue #33、`sim検討2/sim8760_001.ipynb`・`隙間比較_003.ipynb`）も別の入力です。[元入力の特定・再現記録](records/gap_house_replay_2026-11-15.md)を参照してください。

### 保存済み入力でソルバの版を比べる

ソルバを変更したときの結果と計算時間の比較に使います。リポジトリのルートで、ビルド済みsolverとengine依存ライブラリを用いて実行します。

```bash
python3 engine/tools/benchmark_standard_house.py \
  --solver engine/build/vtsimnx_solver \
  --output /tmp/standard-house-ac4
```

既定は年間8760時間です。`--hours 744` で1月、`--baseline-solver /path/to/previous_solver`
で旧版との比較もできます。出力の `summary.json` にはケース名、AC対象室、入力・solverのSHA-256、
完了時間数、反復数、計算時間、旧版との室温・換気量・顕熱の最大差を記録します。
基本ケースの結果を Issue #33 の元入力再現として扱わないよう、`issue33_original_replay: false` も記録します。

隙間などを変更した計算のレポートには、ケース名に加えて **変更内容、倍率、計算期間、入力ハッシュ** を記載してください。

## 基本ケースを計算する

計算サーバーを起動し（[手順](../engine/RUN_FASTAPI.md)）、気象ファイルを渡します。

```bash
export VTSIMNX_API_URL=http://127.0.0.1:8000
python examples/vs_simheat_sample.py /path/to/weather.has --run --results results_ac4
```

年間の消費電力量と平均室温を表示し、主な系列を CSV に保存します。計算せずに入力だけを保存する場合は `--output house_ac4.json` を指定します。

## 入力の組み立て

> **使い方** — 最小の一室は [入力JSONの組み立て](ai_input_guide.md) と [クイックスタート](builder_input_quickstart.md)。この文書は大規模比較の組み立てです。住宅1棟を AI に書かせるときは、この層構造を真似て展開 JSON は書かないでください。[モデル作成を AI に頼むとき](ai_authoring.md)。

以下は [`examples/vs_simheat_sample.py`](../examples/vs_simheat_sample.py) が、気象・壁・スケジュールを builder 入力へどう積むかの説明です。気象ファイルは同梱しません。HASP 形式のデータを利用者が用意します。

---

### 1. 気象データの読み込み

1. HASPファイルのパスを引数（または環境変数 `VTSIMNX_WEATHER_FILE`）で渡し、`weather = vt.read_hasp(...)` で読み込む。
   - 読込列: `外気温`、`外気絶対湿度`、`直達日射量`、`水平面拡散日射量`、`夜間放射量`、`風向`、`風速`。地下温度は読込列ではなく後続の地盤計算で追加する。
   - `外気絶対湿度` は g/kg' であり、節点の `x` へは1000で除して渡す。日射・夜間放射は W/m²。
   - `read_hasp` は固定365日を読み、末尾1時間を先頭へ移して2026年1月1日0時～12月31日23時のindexを付ける。実年や時刻代表位置を自動判定するものではない。
   - SimHeatとの比較では、同一の気象データを両方に使用する。

---

### 2. 日射・夜間放射の計算（solar/nocturnal）

1. `h = vt.standard_house` の方位・傾斜・庇を使う。立地は東京（`h.LAT_DEG=35.69`, `h.LON_DEG=139.76`）。
2. `solar = h.compute_solar(weather["直達日射量"], weather["水平面拡散日射量"])` で壁・屋根に加え、庇付き窓列も載せる。
   - LD南は東西 1.65×2.10 m の2窓を分けて計算し、面積加重ではなく平均を `日射熱取得量（LD_南面ガラス）` に戻す。
   - 子供室南の遮蔽物は庇とバルコニーの正面・両側面。等級4の窓の放射分 SCR と対流分 SCC は SimHeat の InputPart.csv に合わせ、レース（LD・寝室・子供室）を 0.446099 / 0.136472、和室を 0.315864 / 0.0882563、その他を 0.868616 / 0.031384 とする。等級5〜7は各等級の部位表を使う。
3. `nocturnal = h.compute_nocturnal(weather["夜間放射量"])`。

→ これらの列は `h.bind_surface_types(..., solar=solar, nocturnal=nocturnal)` に渡します。

---

### 3. 部屋の気積と材料・層（`rooms`, `layers`, `surface_types`）

部品はカタログから名前で取り出す。取り出したものはコピーなので、編集してもカタログは変わらない。

```python
room_volume = h.rooms["default"]    # 室名 → 計算用気積 [m³]
layers = h.layers["default"]        # 層構成。key の左側（室内側）から外へ並ぶ
surface = h.bind_surface_types(h.surface_types["default"], layers, solar=solar, nocturnal=nocturnal)
```

- 床下・小屋裏の**計算用気積**は、Sim/Heat 表6.3.3どおり水平接続面積×相当高さ（床下0.5 m、小屋裏0.9 m）とする。図面上の幾何学的気積は `h.GEOMETRIC_VOLUME` に参考値としてあり、換気・熱容量には使わない。
- 層は、面の `key`（`室A->室B`）の**室A側から**並べる。外壁一般部は、せっこうボード → 中空層 → グラスウール → 合板 → 通気層 → 木片セメント板の順である（[壁・床・窓 §1](surface_usage.md#1-接続方向と層の順序)）。
- 部位ごとの「表面カタログ」には、外壁一般部、熱橋部、外皮床、天井、屋根、間仕切り、建具、各窓（方位別）などがある。
- 等級4の窓・外部ドアは Sim/Heat 入力U=4.65 から面間 `u_value`（約15.35）へ変換し、`alpha_i=4.4` / `alpha_o=20.3`（対流のみ）とする。

断熱材を変える場合は、`bind_surface_types` に渡す前に `layers` を書き換える。

```python
for layer in layers["外壁_一般部"]:
    if "グラスウール" in layer["key"]:
        layer["t"] = 0.100  # 76 mm → 100 mm
```

---

### 4. builder 入力 `input_data` の構成

サンプルでは、次のような dict を組み立てて `vt.run_calc(base_url, input_data, ...)` に渡しています。

```text
simulation / nodes / ventilation_branches / surfaces / heat_source / humidity_source / aircon
```

#### 4.1 `simulation`

```python
input_data["simulation"] = {
    "index": {
        "start": str(weather.index[0]), "end": str(weather.index[-1]),
        "timestep": 3600, "length": len(weather),
    },
    "warmup": {"start": h.WARMUP_START},  # 12/15 から助走し、結果は 1/1 から
    "log": {"verbosity": 0},              # 年間計算では反復の詳細ログを出さない
}
```

`tolerance` を省略すると、`ventilation`・`thermal`・`convergence` はいずれも 1e-6 になる。⑤Pの例は、換気 5e-7 m³/s、熱・連成 1e-3 を指定している。

`warmup` は典型年の末尾（12/15〜）を前年として建物側の積分に付ける。地盤温度の `ground_temperature_by_depth(..., spinup=True)` とは別で、土壌の助走を建物期間の延長には使わない。結果の DataFrame は評価期間（元の `index`）に揃う。

#### 4.2 `nodes`

```python
input_data["nodes"] = [
    {"key": "外部", "t": weather["外気温"], "x": weather["外気絶対湿度"] / 1000},  # g/kg' → kg/kg'
    {"key": "地下1m", "t": ground},
    *h.room_nodes(h.rooms["default"]),  # 各室・床下・小屋裏・階間
]
```

- `h.room_nodes(...)` は、各室に気積 `v`、`calc_t`・`calc_x`、空気＋内装等の総熱容量 `thermal_mass`（気積×12.6 kJ/(m³·K)）、建材の湿気容量 `moisture_capacity` を付けて返します。湿気容量の単位は J/(kg/kg')で、kg/(kg/kg)とは異なります。標準住宅は材料の応答時定数 `moisture_time_constant_s` を3,600秒に固定します。
- [v2.8.0以降の検証](records/simheat_buffer_doors.md)では、室内建具の面間熱抵抗を修正し、両面を室内条件にしています。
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

```python
import os

base_url = os.getenv("VTSIMNX_API_URL", "http://127.0.0.1:8000")
result = vt.run_calc(base_url, input_data, raise_on_error=True)
temperature = result.get_series_df("thermal_temperature")
power = result.get_series_df("aircon_power")  # W、1時間刻みなら合計/1000 が kWh
```

系列は `get_series_df(...)` を呼んだときに取得します。名前の一覧は[仕様 第十三章 §5](specification/13_output.md#5-主要出力)です。固定流量の換気では圧力の未知数がないので、`vent_pressure` は列のない表になります。

条件を変えて何件も計算するときは、[`vt.run_many`](public_api.md#複数の条件を並列に計算するrun_many) に条件ごとの入力を渡します。

#### Colab で実行する場合

Colab の `127.0.0.1` は Colab 自身を指すので、Colab から到達できる API の URL を設定します。パッケージには `examples/` が含まれないため、リポジトリを取得してから実行します。

```text
!pip -q install git+https://github.com/iguchi-lab/vtsimnx.git@v2.8.1
!git clone -q --branch v2.8.1 https://github.com/iguchi-lab/vtsimnx.git

import os
from google.colab import userdata
os.environ["VTSIMNX_API_URL"] = userdata.get("VTSIMNX_API_URL")
# 認証が必要なとき: os.environ["VTSIMNX_API_KEY"] = userdata.get("VTSIMNX_API_KEY")

!python vtsimnx/examples/vs_simheat_sample.py /content/weather.has --run --results results_ac4
```

この例は v2.8.1 のコードとパッケージを使います。v2.8.0 の比較を再現するときは両方のタグを v2.8.0 に戻してください。v2.8.1 では室内建具の熱抵抗が変わります。標準設定では当該時刻の室温で人体の顕熱と潜熱を配分します。従来の24 ℃固定と比較する場合は両方の環境で入力条件をそろえてください。[人体発熱の設定](../engine/docs/occupant_heat.md)を参照してください。v2.6.0 とは内部発熱の放射配分と等級4の窓係数が異なります。[年間ベンチマーク](records/simheat_951.md)も参照してください。

[人体発熱3方式の比較](records/simheat_280.md) では、自然室温と期間をそろえた理想室負荷を検証しています。前時刻方式は検証用で、公開APIの選択肢は当該時刻と24℃固定です。

---

### 6. 比較前に補正・確認する点

サンプルは検証済みの基準解ではない。地盤の `solar_horizontal` には、法線面直達と水平面拡散の和ではなく、すでに計算した `solar['日射熱取得量（水平上向き）']`（水平面への投影）を渡す。

また、表面の層順、窓の全体Uと面間 `u_value` の関係、ガラスの `SCR/SCC` と受熱面吸収率、付加湿気容量の展開を両ソフトで合わせる。熱容量12.6 kJ/(m³·K)等はこの比較モデルの仮定であり、空気のみの物性値ではない。外皮天井は小屋裏→居室の接続に合わせ、グラスウール 171 mm → せっこうボードの順である。床下・小屋裏換気（5.0回/h）は計算用気積に追随する。

### 7. 実行時の確認ポイント

- 最初に `--output` または `request_output_path` で入力JSONを保存する。
- 失敗時はエラーの内容と `result.log` を確認し、 `input_data` の参照関係（`nodes` と `source/target`）を点検する。
- 入力検査は次の3種類の警告を出す。基本ケースでは計算に影響しない。
  - `duplicate_key_renamed`：同じ室どうしを結ぶ枝や、同じ室の部位に、番号が付く。
  - `unknown_field_stripped`：層の名前（`layers[].key`）は計算に使わない注記なので除かれる。`unknown_keys=error` ではこれがエラーになるので、既定の `strip` で検査し、ほかの項目名の警告がないことを確かめる。
  - `fixed_flow_imbalance`：v2.6.0 では、`外部->和室->ホール` のような連鎖表記の途中の室を読み取れず、釣り合っていても出る。展開後の枝では、全室と外部で流入と流出が一致する。
- まず短い期間（例: 24時間）で通し、次に8760時間へ拡張する。期間を変える際は、気象・日射・発熱・空調等の全配列を同じ範囲に切り出す。
- 気象、境界条件、初期値、助走、時間刻み、制御を統一してから、温湿度・ピーク時刻・期間電力量の差を評価する。他ソフトとの一致は実測妥当性の証明とは区別する。

---

### 8. 関連する文書

- 日射 / 夜間放射の詳細: `solar_usage.md`, `archenv_comfort_nocturnal_wind_usage.md`
- スケジュール（空調・換気・発熱）: `schedule_usage.md`
- surface / materials / layers: `surface_usage.md`
- 利用者向けの入力組み立て導線: `builder_input_quickstart.md`, `node_branch_schema.md`
- builder・API 側の厳密 JSON 仕様: `engine/docs/builder_json.md`


### 等級5・6・7の自然室温モデル

等級4は従来の `default`、等級5・6・7は `grade5`、`grade6`、`grade7` を指定します。
これらは床断熱です。基礎断熱は `foundation4`〜`foundation7` を指定します。室・日除け・換気・発熱は共通です。日射と夜間放射を計算したあと、3つの外皮カタログに同じ等級名を渡します。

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
湿度超過だけでは起動しない。再起動ヒステリシス床は通常機種と同じ既定 0.01 K を使う。詳細は [室温・室湿度の制御モード](aircon.md#8-理想室負荷モード-ideal_room_load) を参照。

