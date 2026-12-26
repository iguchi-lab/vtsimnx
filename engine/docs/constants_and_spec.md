# 定数・仕様一覧（builder と core の対応）

ワークスペース統合時に、**builder** と **core（vtsimnx）** で揃えておく定数・単位・仕様を一覧にしたものです。片方だけ変更すると挙動がずれるため、変更時は両方を確認してください。

単位の利用者向け正本は [`../../docs/units.md`](../../docs/units.md) です。

```mermaid
flowchart LR
    B["builder<br/>surfaces.py 定数"] --> J["solver JSON"]
    C["archenv / materials"] --> S["C++ / Python 計算"]
    J --> S
```

---

## 1. API（builder）で使用する定数

定義場所: `engine/app/builder/surfaces.py`

| 定数名 | 値 | 単位 | 用途 |
|--------|-----|------|------|
| **DEFAULT_ALPHA_I** | 4.4 | W/(m²·K) | 室内側表面の対流熱伝達率 |
| **DEFAULT_ALPHA_O** | 20.3 | W/(m²·K) | 室外側表面の対流熱伝達率 |
| **DEFAULT_ALPHA_R** | 4.7 | W/(m²·K) | 室内表面間の放射熱伝達率（両面の長波放射率 0.9 は既に含む） |
| **DEFAULT_ETA_SW** | 0.8 | — | 短波（日射）の吸収率（外壁日射・ガラス透過日射の床・壁への吸収） |
| **DEFAULT_ETA_LW** | 0.9 | — | 長波の吸収率（夜間放射・発熱の放射配分で表面が吸収するとき） |
| **DEFAULT_EPSILON_LW** | 0.9 | — | 長波放射率（夜間放射の放出側。室内表面間の 4.7 には既に含まれる） |
| **DEFAULT_AIR_V_CAPA** | 1298.0 | J/(m³·K) | 中空層・通気層の空気の体積熱容量（SimHeat で採用の標準値） |

- 室内表面間の放射（4.7）では、両面の放射率 0.9 が既に込まれているため、表面の `eta` は掛けない。
- 日射（短波）には `eta` = 0.8、夜間放射（長波）には `epsilon` = 0.9 を使用する。

---

## 2. Core（vtsimnx）で定義されている関連定数

### 2.1 建築環境定数（`vtsimnx/archenv/archenv.py`）

| 定数名 | 値 | 単位 | 用途 |
|--------|-----|------|------|
| **Air_Cp** | 1.005 | kJ/(kg·K) | 空気の定圧比熱 |
| **Vap_Cp** | 1.846 | kJ/(kg·K) | 水蒸気の定圧比熱 |
| **Vap_L** | 2501.1 | kJ/kg | 水蒸気の蒸発潜熱 |
| **SIGMA_NOCTURNAL** (`Sigma` 互換エイリアス) | 4.88e-8 | — | 夜間放射推算用の工学定数（SI の Stefan–Boltzmann 5.67e-8 ではない） |
| **Solar_I** | 1365 | W/m² | 太陽定数（旧 API の `solar_separation.Kt` だけが使う。直散分離 `sep_direct_diffuse` は `SOLAR_CONSTANT_W` = 1367 W/m² と距離補正を使う） |
| **GAS_CONSTANT_DRY_AIR** | 287.055 | J/(kg·K) | 乾燥空気の気体定数（C++ `archenv::GAS_CONSTANT_DRY_AIR` と同一） |
| **P_ATM** | 101325 | Pa | 標準大気圧 |

- **capa_air(v, t_c=20)**: 容積 v [m³] の空気の熱容量 [J/K]。`v * Air_Cp * air_density(t_c) * 1000`。  
  → 中空層・通気層の**熱容量**は builder では 1298（SimHeat/材料表準拠）を採用しているため、builder と core の `capa_air` は異なる値になる。日射・夜間放射などの**計算**では core の定数のみ使用。

### 2.2 空気密度（どの計算がどれを使うか）

正本定数: C++ `archenv::DENSITY_DRY_AIR` / `archenv::air_density`、Python builder `physical_constants.DENSITY_DRY_AIR`、core `vtsimnx.archenv.air_density`。

| 用途 | 密度の取り方 | 値・式 | 定義場所 |
|------|--------------|--------|----------|
| 開口・圧損の流量係数 | 温度依存（既定）。`"volume"` か `ventilation_opening_density: "rho0"` なら固定 ρ₀ | 風上の `P/(R·T)` | `core/ventilation/mass_flow.h`、`flow_curve.h` |
| 隙間・ファン・固定流量の体積流量 | 密度を使わない | — | `flow_calculation.h` |
| 節点の空気収支、熱・湿気の移流 | 温度依存（既定）。指定風量の枝と `"volume"` では固定 ρ₀ | 風上の `P/(R·T)`。ρ₀=1.2 kg/m³ | `mass_flow.h`、`archenv.h` `DENSITY_DRY_AIR` |
| 濃度の移流 | `simulation.concentration_basis` による | [仕様 第十章 §1](../../docs/specification/10_concentration.md#1-適用範囲及び単位) | `transport/concentration_flow.h` |
| 室空気の蓄湿、基準の熱容量 ρ₀·cp | 固定 ρ₀ | 1.2 kg/m³、1.2 × 1006 | `archenv.h`、builder `DRY_AIR_RHO_CP` |
| 煙突効果・浮力の高さ補正 | 温度依存 | `P/(R·T)` | `archenv::air_density` |
| 快適性・CRIEPI コイル側質量流量 | 温度依存 | `P/(R·T)` | 同上 |
| 中空層・通気層の**熱容量**（builder） | 体積熱容量 | 1298 J/(m³·K) | `DEFAULT_AIR_V_CAPA`（SimHeat 準拠。ρ₀·cp とは別） |

- **air_density(θ)**: 理想気体 `P_ATM / (GAS_CONSTANT_DRY_AIR * (θ + 273.15))`（C++/Python 同一）。旧近似 `353.25 / T` は使わない。
- 表の「既定」は質量流量収支（`simulation.ventilation_balance` 省略）の場合。`ventilation_density: "moist"` では湿度も密度に反映する。使い分けの規範は[仕様 第七章 §2](../../docs/specification/07_ventilation.md#21-密度の扱い)。

### 2.3 材料テーブル（`vtsimnx/materials/table.py`）

- **lambda**: 熱伝導率 [W/(m·K)]
- **v_capa**: 体積熱容量 [J/(m³·K)]。内部テーブルは [kJ/(m³·K)] で保持し、公開用 `materials` で ×1000 して [J/(m³·K)] に統一。
- **中空層**の v_capa: 内部 1.298 → 公開時 **1298** J/(m³·K)。builder の `DEFAULT_AIR_V_CAPA` と一致させる想定。

### 2.4 日射・ガラス（`vtsimnx/archenv/solar_gain.py`）

| 引数名 | デフォルト | 用途 |
|--------|------------|------|
| **glass_tau_diffuse** | 0.808 | 拡散日射の透過率（ガラス） |
| **albedo** | 0.1 | 地面の日射反射率 |

---

## 3. 単位の約束（builder と core で共通）

| 項目 | 単位 | 備考 |
|------|------|------|
| 熱伝導率 lambda | W/(m·K) | 層の `lambda` |
| 厚さ t | m | 層の `t`。mm で渡すと熱容量が約1000倍になるので注意 |
| 体積熱容量 v_capa | J/(m³·K) | 層の `v_capa`、core の公開 `materials` と同じ単位 |
| 熱抵抗 thermal_resistance | m²·K/W | 中空層の `thermal_resistance`（r_value / r） |
| 面積 area | m² | 表面の面積 |
| 放射・日射 | W/m² | core の原則。必要に応じて関数内で換算 |
| 温度 | 摂氏 | core の原則 |

---

## 4. 変更時の確認ポイント

- **空気の体積熱容量**  
  builder: `DEFAULT_AIR_V_CAPA`（1298）。  
  core: 材料表の「中空層」v_capa 1.298（公開時 1298）、`capa_air()` は 1.2×1005 で別用途。中空層・通気層の**熱容量**は builder の 1298 に合わせる。
- **室内表面間の放射 4.7**  
  両面の長波放射率 0.9 を込めた値。室内表面間の放射コンダクタンスでは表面の `eta` を掛けない。
- **短波 0.8・長波 0.9**  
  日射吸収・夜間放射・発熱の放射配分で builder が使用。core で日射を計算する場合も同じ考え方で揃えるとよい。
- **材料の v_capa**  
  builder の層の `v_capa` と core の公開 `materials` はともに [J/(m³·K)]。core の内部テーブルは [kJ/(m³·K)] なので、公開時 ×1000 を忘れないこと。
