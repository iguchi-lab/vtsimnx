### エアコンモデル（acmodel）の概要

このドキュメントは、C++ の `acmodel`（`/acmodel`）が提供する **エアコンCOP/電力推定モデル**について、入力（`ac_spec` / 運転点入力）と出力、solver との接続をまとめたものです。

> **実装説明** — 各モデルの式・電力と COP の算定経路・失敗時の扱いの規範は [仕様 第十二章](../../docs/specification/12_power.md)。この文書はクラス・入出力の型・ログに対応付けます。

- 制御ループ: [`aircon_control.md`](aircon_control.md)
- `ac_spec` キー一覧: [`aircon_control.md`](aircon_control.md#10-ac_spec-リファレンス)

---

### 1. モデルの種類と選択

`acmodel::AirconModelFactory::createModel(typeStr, spec)` で選択します。

```mermaid
flowchart LR
    SPEC["ac_spec + model"] --> F["AirconModelFactory"]
    F --> CR["CRIEPI"]
    F --> RAC["RAC<br/>既定"]
    F --> DC["DUCT_CENTRAL"]
    F --> LE["LATENT_EVALUATE"]
    IN["InputData<br/>T,X,Q,V…"] --> M["選択モデル"]
    M --> OUT["COP / 電力"]
```

- `CRIEPI`（`CRIEPIModel`）: CRIEPI系の係数モデル（カタログから係数同定、風量必須）
- `RAC`（`RACModel`）: ルームエアコンモデル（顕熱/潜熱、着霜補正等、BECC 4-3節準拠）
- `DUCT_CENTRAL`（`DuctCentralModel`）: ダクト式セントラル空調（仕様は `rtd`/`mid`/`min` 等）
- `LATENT_EVALUATE`（`LatentEvaluateModel`）: 潜熱評価モデル（細井式）

**モデル指定**  
- builder 入力の `aircon.model`（未指定時は **`RAC`** がデフォルト）
- solver 入力の `nodes[].model`（未指定時は parser が **`RAC`** をデフォルト適用）

能力上限の参照（solver 側）: `Q.<mode>.max` を優先し、無い場合は `Q.<mode>.rtd`、それも無い場合は `Q.<mode>.mid`。詳細は [`aircon_control.md`](aircon_control.md) の §6 と §10 を参照。

---

### 2. solver から acmodel に渡す入力（運転点）

solver 側は、各タイムステップのエアコン運転点を `acmodel::InputData` として渡します。

- `T_in` / `T_ex` : 室内/外気温度 \([°C]\)
- `X_in` / `X_ex` : 室内/外気絶対湿度 \([kg/kg(DA)]\)
- `Q` : 要求能力（全熱） \([W]\)
- `Q_S` / `Q_L` : 顕熱/潜熱処理量 \([W]\)
- `V_inner` / `V_outer` : 内外風量 \([m³/s]\)

#### 湿度入力と潜熱の扱い（重要）

- `calc_flag.x=true` の場合、solver は **ネットワーク上の `current_x`** を優先して `X_in/X_ex` に入れます。
- 外気ノード等で `x` が取得できない場合は、警告のうえ **JIS固定条件へフォールバック**します（互換挙動）。
- 冷房時の潜熱 `Q_L` は `ac_spec.latent_method` に応じて **AirconController 側で算出**され、その結果を acmodel へ渡します。

---

### 3. ac_spec（仕様JSON）の最低限の形

全モデル共通で、基本的に `Q`（能力）と `P`（消費電力）が必要です。

#### 3.1 共通：`Q` と `P`

- `Q`: `{ "cooling": {...}, "heating": {...} }`
- `P`: `{ "cooling": {...}, "heating": {...} }`

内部では `min/rtd/max` のようなキー（例）を参照します（モデルにより利用範囲は異なります）。

#### 3.2 CRIEPI: 風量

CRIEPI 系では、仕様として以下を使います（代表）:

- `V_inner`: `{ "cooling": {"rtd": ...}, "heating": {"rtd": ...} }`
- `V_outer`: `{ "cooling": {"rtd": ...}, "heating": {"rtd": ...} }`

※ `Pc`（定数消費電力）や多項式係数は、初期化時に `ac_spec` から計算され、`getModelParameters()` で参照できます。

最小例（CRIEPI向けの例）:

```json
{
  "Q": {
    "cooling": {"min": 0.7, "rtd": 2.2, "max": 3.3},
    "heating": {"min": 0.7, "rtd": 2.5, "max": 5.4}
  },
  "P": {
    "cooling": {"min": 0.095, "rtd": 0.395, "max": 0.780},
    "heating": {"min": 0.095, "rtd": 0.390, "max": 1.360}
  },
  "V_inner": {"cooling": {"rtd": 0.2016667}, "heating": {"rtd": 0.2183333}},
  "V_outer": {"cooling": {"rtd": 0.4700000}, "heating": {"rtd": 0.4250000}}
}
```

#### 3.2.1 CRIEPIモデル（論文の考え方：冷房運転）

`CRIEPIModel` の背景として、CRIEPI（電力中央研究所）による「家庭用エアコンの熱源特性モデル」（冷房運転）があります。
本モデルは、カタログ（仕様書）情報から機器固有パラメータを同定し、任意の室内外条件・負荷条件で COP/電力を推定することを目的としています（詳細は論文参照）。

- **基本関係**:
  - 成績係数: \(COP = Q/P\)
  - 消費電力の分解: \(P = P_{comp} + P_{aux}\)（圧縮機＋補機/ファン等）
- **モデルの骨格（概念）**:
  - 冷凍サイクルの「理論成績係数」と「実成績係数」の比（効率）を導入し、運転条件（室内外温湿度、風量、負荷）から COP/電力を推定する
  - 仕様書の公表値（能力・消費電力・風量など）から、機器固有の定数項（補機電力相当）や係数を決める

参考（CRIEPI論文）: [家庭用エアコンの熱源特性モデルの開発（その1：冷房運転時モデル）](https://doi.org/10.18948/shase.38.190_41)

**冷凍サイクル温度差の下限（vtsimNX独自補正）**: 凝縮温度と蒸発温度の差 ΔT が小さい/負（外気が室内より低い冷房、外気が室内より高い暖房）になると閉形式の COP が発散・負になるため、ΔT に下限 5 K を設けます（`criepi_lift.h` の `criepiMinimumLiftK()`、`getModelParameters()["min_cycle_delta_t"]`）。下限に当たる運転点では理論 COP が頭打ちになり、COP は有限・正のままです（`AirconPowerFailed` を避ける）。JIS の min/rtd/max 点の COP は仕様値の ±1% 以内を保ちます。

比較検証に限り `VTSIMNX_CRIEPI_LIFT_GUARD=0` でこの下限を外せます。温度差が正でない場合などは電力計算が停止します。設定した下限は `schema.json` の `criepi_minimum_lift_K` で確認できます。各運転点での補正適用は詳細ログ（verbosity 2）で確認してください。

**同定点の一致は検証ではない**: JIS の min/rtd/max 点での一致は、その3点で係数を同定しているための構成上の性質です。中間負荷や JIS 以外の条件の COP は、実測・メーカー性能表と照合していない推定です。畳数別カタログ（`vtsimnx.models.room_ac`）での比較は [照合の記録（issue #147）](../../docs/records/room_ac_catalog_cop_2026-12-14.md) を参照してください。

#### 3.3 RAC: 追加仕様（例）

RAC は Python版互換の実装で、例えば以下のフラグを参照します:

- `dualcompressor`（bool）

また、冷房/暖房で外気条件（温度・湿度）が式に入ります。特に **外気絶対湿度 `X_ex`** を運転点入力として必要とします。

最小例（RAC向けの例）:

```json
{
  "Q": {
    "cooling": {"rtd": 2.2, "max": 2.8},
    "heating": {"rtd": 2.2, "max": 3.6}
  },
  "P": {
    "cooling": {"rtd": 0.455, "max": 0.745},
    "heating": {"rtd": 0.385, "max": 1.070}
  },
  "dualcompressor": false
}
```

#### 3.3.1 RACモデル（資料の考え方：直吹き壁掛けルームエアコン）

`RACModel` は、住宅用の「直吹き形かつ壁掛け形（家庭用）」ルームエアコンを対象とした計算手法（章4-3）を背景に、外気条件・部分負荷・補正係数等を考慮して、消費電力や最大出力を推定します（詳細は資料参照）。

- **適用範囲（概念）**:
  - 家庭用の直吹き壁掛け形（マルチタイプは対象外）
- **補正の考え方（例）**:
  - 室内機吹出風量に関する補正係数 \(C_{af}\)
  - デフロストに関する補正係数 \(C_{df}\)（主に暖房側）
  - 室内機吸込み湿度に関する補正係数 \(C_{hm}\)
- **単位系の注意**:
  - 仕様の「能力」は \(q_{rtd}\,[W]\) が基本だが、途中の計算では負荷/処理量を \(MJ/h\) で扱う式があり、換算（\(W \leftrightarrow MJ/h\)）が前提になる

参考（RACモデル資料）: [第四章 暖冷房設備／第三節 ルームエアコンディショナー（Ver.08, 2025.04）](https://www.kenken.go.jp/becc/documents/house/4-3_250401_v08.pdf)

#### 3.4 DUCT_CENTRAL / LATENT_EVALUATE の仕様

- **DUCT_CENTRAL**: `Q` / `P` に加え `P_fan`、`V_inner`（必要に応じ `V_outer`）を `cooling` / `heating` ごとに `rtd` / `mid` / `min` / `dsgn` 等で指定。能力上限は solver が `Q.<mode>.max` → `rtd` → `mid` の順で参照。
- **LATENT_EVALUATE**: 同様に `Q` / `P` / `P_fan` / `V_inner` 等。潜熱評価式用の熱交換器面積は定格能力から算出。

DUCT_CENTRAL では、運転点入力として `InputData.V_vent`（換気分風量, [m3/s]）を扱います。`V_outer` とは独立です。既定は `0 m3/h` です。

solver 連成では、`model="DUCT_CENTRAL"` の `InputData.V_inner` に、処理熱量に応じて更新した目標風量（の回路網での実風量）を渡します。目標風量の決め方（基準熱量、`min_process` による下限、`vol_zero`）は [仕様 第十一章 §4.2](../../docs/specification/11_equipment.md#42-duct_central-の風量) です。カタログの `Q.min` は風量の下限に使いません。

実装上の pyhees 整合ポイント（送風機式、デフロスト境界、内訳回帰）は `docs/duct_central_model_validation.md` を参照してください。

モデル別の ac_spec の最小形・推奨キーは `docs/aircon_control.md` を参照してください。

#### 3.5 JIS 定格点の COP とカタログ COP（RAC / DUCT_CENTRAL）

CRIEPI は JIS の min/rtd/max 点で仕様値 COP を ±1% 以内で再現します。一方、RAC と DUCT_CENTRAL は、JIS 定格点に `Q.rtd` を与えてもカタログ COP（`Q.rtd/P.rtd`）になりません。どちらも pyhees の式の定義どおりで、実装の不具合ではありません。規範は [仕様 §3.1](../../docs/specification/12_power.md#31-jis-定格点の-cop)・[§5.1](../../docs/specification/12_power.md#51-jis-定格点の-cop) です。

| モデル | ずれの原因 | 該当箇所 | カタログ COP に一致する条件 |
|---|---|---|---|
| RAC | 処理負荷を補正比（冷房 `C_AF_C*C_HM_C=0.9775`、暖房 `C_AF_H*C_df_H=0.8`）で割ってから部分負荷特性 f を評価する | `RACModel::estimateCoolingCOP` の `Q_dash_T_C`、`estimateHeatingCOP` の `Q_dash_T_H` | 処理負荷を補正比×`Q.rtd` にする |
| DUCT_CENTRAL（共通） | 送風機電力は `P_fan.rtd*V/V_dsgn`（`calculateFanPower`）、定格理論効率は `V_rtd` で評価する | `calculateFanPower`、`e_th_rtd_*` | `V_inner.dsgn = V_inner.rtd`、かつ V=V_rtd |
| DUCT_CENTRAL（冷房） | 定格理論効率は潜熱込み（吸込27°C・X=0.010376）。運転点の表面温度は `Q_S` だけから求める | `solveCoolingSurfaceTempByBisect`、`coolingSurfaceTempEval` | 上記に加え、顕熱比約0.81 |

- RAC の `P.rtd` は送風機を含む機器全体の電力で、f の比でまとめて増減します。湿度は暖房のデフロスト判定（`X_ex`）にしか使わず、冷房の電力は `Q_S+Q_L` の合計だけで決まります。
- DUCT_CENTRAL の `P` は圧縮機と送風機の和です。`e_hs_rtd = Q.rtd/(P.rtd - P_fan.rtd)` のように送風機分を除いて効率を定めます。
- 恒等関係と表の数値は `test_acmodel_core.cpp` の「issue #127」ブロックで回帰しています。

---

### 4. 出力

`estimateCOP(mode, input)` の戻り値は `acmodel::COPResult` です。

- `COP` : 成績係数 \([-]\)
- `power` : 消費電力 \([kW]\)
- `valid` : 計算が有効か
- `logMessages` : 詳細ログ（verbosityに応じて solver が出力）

solver 側（`AirconController::estimatePowerAndCOPForAircon`、`aircon/aircon_power.cpp`）は `power` を \([W]\) に変換し、再熱電力を加えて出力します。`valid=false`・非有限・`power<=0`・`COP<0` は例外とし、`evaluatePowerOutputs` が `ErrorCode::AirconPowerFailed` に包んで計算を止めます（[仕様 §2](../../docs/specification/12_power.md#2-ソルバからの呼出し)）。通常の時系列出力では1回の機器評価から電力とCOPを取得します。詳細ログ（verbosity 2以上）ではログの順序と件数を保つため個別に評価します。

単位の注意:

- `ac_spec` の `Q`/`P` はモデル実装により **kW前提の項目がある**ため、入力は既存仕様に揃えてください（solver側のエアコン制御は W で扱い、acmodel内部で必要に応じて換算します）。

---

### 5. ログ

acmodel は `acmodel::setLogger()` と `acmodel::setLogVerbosity()` でログ制御します。
solver 側で `verbosity>=2` のとき、モデル内部の詳細ログを出力します。

---

### 6. 関連ドキュメント

- モデル別 ac_spec 一覧: `docs/aircon_control.md`
- エアコン制御・能力上限: `docs/aircon_control.md`
- builder 入力: `docs/builder_json.md`
- シミュレーション全体: `docs/simulation_overview.md`
- 参考文献（CRIEPI冷房モデル）: [家庭用エアコンの熱源特性モデルの開発（その1）](https://doi.org/10.18948/shase.38.190_41)
- 参考文献（RACモデル）: [第四章 暖冷房設備／第三節 ルームエアコンディショナー（Ver.08）](https://www.kenken.go.jp/becc/documents/house/4-3_250401_v08.pdf)


