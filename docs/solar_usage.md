# 日射（`vtsimnx.archenv.solar`）

> **使い方（Python 前処理）** — JSON の意味は [入力JSONの組み立て](ai_input_guide.md)。壁への載せ方は [surfaces](surface_usage.md)。

入力 JSON を書く前に、太陽位置と面・窓の日射取得 [W/m²] を Python で求めるときの案内です。結果は `surfaces[].solar` などに渡します。

手順は次の2つです。

1. 太陽位置（高度・方位）を求める
2. 全天／直達／拡散から、任意面や窓の `solar_gain` を求める

---

## 1. 座標系と用語（最初にここだけ確認）

- 太陽方位角 `AZs`（本モジュール独自系）
  - `0` = 南
  - `-90` = 東
  - `+90` = 西
  - `±180` = 北
- 面方位角 `azimuth_deg` も同じ座標系
- 面傾斜角 `tilt_deg`
  - `0` = 水平上向き
  - `90` = 鉛直
- 日射の基本量
  - `ghi`（GHI）: 水平面全天日射照度 [W/m²]
  - `dni`（DNI）: 法線面直達日射量
  - `dhi`（DHI）: 水平面拡散日射量

---

## 2. 公開関数一覧

### `sun_loc(idx, lat=..., lon=..., td=...)`

簡易式（赤緯・均時差・時角）で太陽位置を計算します。

- 用途: 高速に太陽位置を出したいとき
- 入力:
  - `idx`: `DatetimeIndex`
  - `lat`, `lon`: 緯度・経度（deg）
  - `td`: 時刻補正（h）
- 出力（主な列）:
  - `solar_altitude_deg`
  - `solar_azimuth_deg`
  - `sin/cos` 系の中間列

### `astro_sun_loc(idx, lat=..., lon=..., td=...)`

`astropy` を使った高精度太陽位置計算です。

- 用途: 精度重視（`astropy` が必要）
- 入力:
  - `lat`, `lon` は float（deg）でも DMS 文字列でも可
- 出力（主な列）:
  - `solar_altitude_deg`
  - `solar_azimuth_deg`（南0°・東負・西正へ変換済み）

### `sep_direct_diffuse(s_ig, s_hs, min_sun_alt_deg=0.0, *, model="erbs", dew_point=None)`（下位ユーティリティ）

全天日射量（GHI）と太陽高度から直散分離します。モデルと計算条件は「拡張アメダス気象データ」解説書 8.2.1 の SplitG に合わせています。

- 定義場所: `vtsimnx.archenv.solar_separation`（配列版は `split_global_irradiance`）
- 通常利用では `solar_gain_by_angles` が内部で呼ぶため、直接呼ばないことも多いです

- 入力:
  - `s_ig`: GHI [W/m²]（index は `DatetimeIndex`。年間通日を大気外日射量の距離補正に使う）
  - `s_hs`: 太陽高度（deg）
  - `model`: 直散分離モデル（下表。既定 `"erbs"`）
  - `dew_point`: 露点温度 [°C] の Series（`"perez"` だけが使う。省略時は可降水量の区分を「なし」として扱う）
  - `use_delta_kt_prime`: Perez で前後の時刻との Kt' の差を使う（既定 True。系列は時刻順であること）
- 出力:
  - `clearness_index_kt`
  - `dhi`
  - `dni`

| `model` | 推定する量 | 式（解説書） | 備考 |
|---|---|---|---|
| `"erbs"`（既定） | 水平面天空日射量 | 8.24〜8.27 | Kt > 0.80 で Id = 0.165 IG。Kt = 0.8 で連続 |
| `"udagawa"` | 法線面直達日射量 | 8.20〜8.23 | Kc を境に 2 式を使い分ける |
| `"nagata"` | 水平面天空日射量 | 8.19, 8.43, 8.44 | 快晴が前提。Bouguer 式と連立して大気透過率 P を求める |
| `"watanabe"` | 水平面天空日射量 | 8.28, 8.29, 8.43, 8.44 | Bouguer 式と連立して P を求める |
| `"perez"` | 法線面直達日射量 | 8.30〜8.42 | DIRINT。補正係数表は pvlib から転記（BSD 3-Clause、`_dirint_coeffs.py`） |

共通の計算条件（すべてのモデルに適用）:

- 太陽定数は 1367 W/m²（WMO CIMO-VIII, 1981）。法線面大気外日射量は `1 + 0.033 cos(2πn/365)` で距離補正する
- 太陽高度が 3° 未満の時刻は 3° として計算する（`min_calc_altitude_deg`）
- Nagata・Watanabe の大気透過率 P は 0.85 以下とする。上限で足りない分は天空日射量に含める
- 太陽高度が `min_sun_alt_deg`（既定 0°）以下の時刻は、全天日射量をすべて天空日射量とする
- 分離後は常に `IG = Ib sin h + Id`（式 8.16、h は 3° 以上）を満たし、Ib は 0 以上・法線面大気外日射量以下、Id は 0 以上に収める

解説書 8.2.1 (3) の比較（気象庁 14 地点の法線面直達日射量）では、平均 RMSE は Perez 0.254、Erbs 0.260、Udagawa 0.305、Watanabe 0.345、Nagata 0.430 MJ/(m² h) で、解説書は Perez を推奨法としています。vtsimnx の既定は、従来との連続性から Erbs です。

旧版（v1.11 まで）の Erbs は、Kt > 0.80 の係数が 0.365 になっていました（原式は 0.165）。また太陽定数 1365 W/m²・距離補正なし・太陽高度の下限なしで計算していました。

### `solar_gain_by_angles(...)`

任意の面（方位角・傾斜角）のsolar_gainを計算する基本APIです。

代表的な引数（主要部）:

```text
solar_gain_by_angles(
    *,
    azimuth_deg, tilt_deg, lat_deg=..., lon_deg=...,
    ghi=None, dni=None, dhi=None,
    glass=False, return_details=False,
    use_astro=False, time_alignment="timestamp", timestamp_ref="start",
    min_sun_alt_deg=0.0, solar_mode="all",
    separation_model="erbs", dew_point=None,
)
```

- 主な入力:
  - 幾何: `azimuth_deg`, `tilt_deg`, `lat_deg`, `lon_deg`
  - 日射（次のいずれか）
    1. `ghi` のみ（内部で直散分離。`separation_model` で選ぶ。既定 Erbs）
    2. `ghi + dni`（`dhi` を復元）
    3. `dni + dhi`（そのまま使用）
  - 入力分岐の判定ルール（実装準拠）
    - `dni` と `dhi` が両方ある場合: それらを優先して使用（直散分離は使わない）
    - `dni` があり `dhi` がない場合: `ghi` から `dhi = ghi - dni*sin(hs)` を復元
    - `ghi` のみの場合: `separation_model`（既定 Erbs）で `dni/dhi` を推定
    - `ghi + dhi`（`dni` なし）は未対応（`TypeError`）
  - インデックス要件
    - `ghi` / `dni` / `dhi` の index は `DatetimeIndex` であること
    - 複数入力を与える場合、index は完全一致していること（不一致は `ValueError`）
  - そのほか: `glass`, `return_details`, `solar_mode`, `use_astro`, `time_alignment`, `timestamp_ref`
- 出力:
  - 既定: `solar_gain` の `Series` を返す
  - `return_details=True` のとき `DataFrame` を返し、`cos_incidence`、直達/拡散/反射、`dni`/`dhi`/`solar_altitude_deg`/`solar_azimuth_deg` を含む
  - 列名の正本は英語（`vtsimnx.archenv.columns`）。日本語への変換は `rename_to_japanese`
  - `glass=False` は壁面、`glass=True` はガラスを対象に内訳を作る

### `solar_gain_by_angles_with_shade(...)`

`solar_gain_by_angles` に窓シェードの幾何遮蔽（直達のみ低減）を加えた拡張APIです。

代表的な引数（主要部）:

```text
solar_gain_by_angles_with_shade(
    *,
    azimuth_deg, tilt_deg, window_width, window_height, shade_coords,
    shade_origin_mode="window_center",
    lat_deg=..., lon_deg=...,
    ghi=None, dni=None, dhi=None,
    glass=False, return_details=False,
    use_astro=False, time_alignment="timestamp", timestamp_ref="start",
    min_sun_alt_deg=0.0, solar_mode="all",
    separation_model="erbs", dew_point=None,
)
```

- 追加入力:
  - `window_width`, `window_height`
  - `shade_coords`
    - 単一ポリゴン: `[(x, y, z), ...]`
    - 複数ポリゴン: `[[(x, y, z), ...], ...]`
  - `shade_origin_mode`
    - `"window_center"`: 窓中心基準
    - `"window_top_center"`: 窓上端中央基準
- シェード座標の意味（窓ローカル座標）
  - `x`: 右正
  - `y`: 上正
  - `z`: 外向き法線方向正（窓面は `z=0`）
- 挙動:
  - 拡散・反射は**変更しない**
  - 直達のみ `sunlit_ratio = 1 - shade_ratio` を掛ける（`shade_ratio`: 被影率）
  - 複数ポリゴンは重なりを二重計上しない（和集合面積）
- 追加出力列:
  - 既定: `solar_gain` の `Series`
  - `return_details=True` のとき `shade_ratio`, `sunlit_ratio` を含む詳細 `DataFrame`

---

## 3. よく使う例

最初に用語だけ整理:

- `ghi` (Global Horizontal Irradiance): 水平面全天日射照度 [W/m²]
- `dni` (Direct Normal Irradiance): 法線面直達日射量
- `dhi` (Diffuse Horizontal Irradiance): 水平面拡散日射量

HASP 等の気象データを使う場合は、典型的に
`ghi = df["ghi"]`、`dni = df["直達日射量"]`、`dhi = df["水平面拡散日射量"]`
のように対応付けて渡します（データに `ghi` がない場合は `dni + dhi` で使う運用でも可）。

### 3-1. 基本（DNI + DHI を直接与える）

```python
import pandas as pd
import vtsimnx as vt

idx = pd.date_range("2026-06-21 09:00:00", periods=6, freq="1h")
s_dni = pd.Series(800.0, index=idx)  # dni: 法線面直達日射量
s_dhi = pd.Series(100.0, index=idx)  # dhi: 水平面拡散日射量

out = vt.solar_gain_by_angles(
    azimuth_deg=0.0,   # 南面
    tilt_deg=90.0,     # 鉛直
    lat_deg=35.0,
    lon_deg=139.0,
    dni=s_dni,
    dhi=s_dhi,
    glass=False,  # 壁面
)

print(out.head())
```

### 3-2. `ghi` のみ（内部で直散分離）

```python
import pandas as pd
import vtsimnx as vt

idx = pd.date_range("2026-06-21 06:00:00", periods=12, freq="1h")
s_ghi = pd.Series(300.0, index=idx)  # GHI [W/m²]

out = vt.solar_gain_by_angles(
    azimuth_deg=-90.0,  # 東面
    tilt_deg=90.0,
    lat_deg=35.0,
    lon_deg=139.0,
    ghi=s_ghi,
)
```

### 3-3. シェードあり（複数ポリゴン）

```python
import pandas as pd
import vtsimnx as vt

idx = pd.date_range("2026-06-21 09:00:00", periods=8, freq="1h")
s_dni = pd.Series(700.0, index=idx)  # dni
s_dhi = pd.Series(120.0, index=idx)  # dhi

shade_polys = [
    # 庇（上側）
    [(-1.0, 1.0, 0.4), (1.0, 1.0, 0.4), (1.0, 0.7, 0.4), (-1.0, 0.7, 0.4)],
    # 左袖壁（例）
    [(-1.0, 1.0, 0.3), (-0.8, 1.0, 0.3), (-0.8, -1.0, 0.3), (-1.0, -1.0, 0.3)],
]

out = vt.solar_gain_by_angles_with_shade(
    azimuth_deg=0.0,
    tilt_deg=90.0,
    window_width=2.0,
    window_height=2.0,
    shade_coords=shade_polys,
    shade_origin_mode="window_center",
    lat_deg=35.0,
    lon_deg=139.0,
    dni=s_dni,
    dhi=s_dhi,
    glass=True,  # ガラス面を対象にする
    return_details=True,
)

print(out[["shade_ratio", "sunlit_ratio"]].head())
```

---

## 4. 物理モデル・単位・時刻基準

- `ghi`、`dni`、`dhi` と `solar_gain` は、このガイドでは W/m² の日射照度として扱う。面積を掛ける前の量である。Wh/m² の区間積算値は区間長 [h] で除してから入力する。
- 天空拡散は等方天空、地面反射は `ground_albedo`（既定0.2）と天空・地面の形態係数による近似である。
- `glass=False` は面への入射日射であり、壁の吸収日射そのものではない。`glass=True` は直達の入射角補正と拡散・反射の透過補正（`glass_tau_diffuse`、既定0.808）を施す。任意製品の窓性能を自動再現するものではない。builder 側の `SCR`、`SCC`、受熱面 `eta` との重複を避ける（[表面ガイド](surface_usage.md)）。
- 簡易太陽位置式は標準子午線135°E、Astropy経路は入力時刻から9時間を引く実装である。日本標準時の timezone-naive な `DatetimeIndex` を用い、UTC・他地域時刻をそのまま渡さない。`sun_loc`/`astro_sun_loc` 単独の `td` 既定値は -0.5 h。一方、`solar_gain_by_angles` の既定 `time_alignment="timestamp"` は入力時刻で評価する。
- `time_alignment="center"` は等間隔データの開始時刻なら半刻み加算、終了時刻なら半刻み減算して太陽位置を評価する。日射量自体の時間平均を再計算する機能ではない。

## 5. 実務上の注意

- `DatetimeIndex` は日射データと同じインデックスを使う
- `ghi + dhi`（`dni` なし）は未対応。`ghi` のみ、`ghi + dni`、`dni + dhi` のいずれかを使う
- `ghi` / `dni` / `dhi` を複数与える場合、index は完全一致が必要
- `time_alignment="center"` を使う場合は `timestamp_ref`（`"start"`/`"end"`）を意識する
- `solar_mode="diffuse_only"` は、直達を0扱いにしたいケース（周辺遮蔽を別途見たい場合など）に便利
- `solar_gain_by_angles_with_shade` のシェード幾何は窓ローカル座標で統一する
- 影計算は幾何学ベースのため、詳細形状が複雑な場合はポリゴン分割して与えると扱いやすい
- 日射データの引数は `ghi` / `dni` / `dhi` を使う（旧日本語名は廃止）

