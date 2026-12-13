### 計算モデルの物理・数学メモ（VTSimNX）

> **実装説明** — 改修時に壊れやすい **符号・単位・離散化・安定性** の注意点です。式と規範は [仕様書](../../docs/specification/README.md)、物理の背景は [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md) です。

計算ループの位置づけは [`simulation_loops.md`](simulation_loops.md)、壁モデルの規範は [仕様 第八章](../../docs/specification/08_thermal.md) を参照してください。

---

### 1. 基本：ネットワークの熱収支

熱ネットワークはノード温度 \(T\) を未知数とし、各ノードで熱収支を組み立てます（内部は \([W]\) ベース）。

```mermaid
flowchart TB
    G["伝導・対流<br/>q = G (Ts − Tt)"] --> BAL["ノード熱収支"]
    Q["heat_generation [W]"] --> BAL
    ADV["移流 ρ cp |V̇| (Tup − Tdown)"] --> BAL
    BAL --> SOL["A T = b"]
```

- **伝熱（conductance）**: \(q = G\,(T_s - T_t)\)（\(G\): \([W/K]\)）
- **発熱（heat_generation）**: \(q\) を外力として加える（\([W]\)、スカラー/時系列）
- **移流（advection）**: 換気流量により \(q \approx \rho c_p |\dot V| (T_{up} - T_{down})\)

どの項が「右辺（既知）」に入り、どの項が「係数行列（未知温度）」に入るかは **calc_t の有無**で変わります。

---

### 2. 単位の約束（特に混ざりやすい点）

- solver内部の熱収支は **\[W]**
- RC法（層分割）:
  - 伝熱ブランチ `conductance`: **\[W/K]**（builderが面積込みで生成）
  - 層ノードの `thermal_mass`: **\[J/K]**
- 応答係数法（CTF / `response_conduction`）:
  - 係数は **面積あたり（per m²）**で扱う（option B）
  - `resp_a_*`, `resp_b_*`: \([W/m^2/K]\)
  - `resp_c_*`: 無次元
  - solver側で温度項に **面積 \(A\)** を掛けて \([W]\) に変換する（よって `area` 必須）

換気（風量）の単位について（重要）:

```mermaid
flowchart LR
    IN["入力 vol / q_max<br/>m³/s"] --> B["builder<br/>換算しない"]
    B --> S["solver FlowRateMap<br/>m³/s"]
    S --> T["熱移流 ρcpV̇ → W"]
    S --> X["湿気移流 ρV̇ → kg/s"]
    S --> C["濃度移流 V̇ ベース"]
```

- 入力の `vol` / fan の `q_max` / `q1` は **m3/s**（正本: [`../../docs/units.md`](../../docs/units.md)）
- builder は風量を **換算しない**（そのまま solver JSON へ渡す）
- 換気回路網の **C++ solver 内部**が扱う風量は常に **体積流量 \(\dot V\) \([m^3/s]\)** です
  - `ventilation_branches[].vol`（`fixed_flow` / `has_prescribed_vol`）も solver 入力時点では \([m^3/s]\)
  - `FlowRateMap` / `FlowBalanceMap` / `ventilationTolerance` も **体積流量収支 [m³/s]**（質量収支ではない）
  - Ceres の `function/parameter/gradient_tolerance` は相対停止条件であり、`ventilationTolerance` とは別物
  - ログの「Ceres相対停止 (CONVERGENCE)」は最適化の停止であり、物理合否ではない。物理合否は各 calc_p ノードで \(|balance| \le ventilationTolerance + ventilation\_relative \cdot \sum_j |Q_{ij}|\)（`ventilation_relative` 未指定時は 0、従来どおり絶対値のみ）。規範は[仕様 第七章 §6.1](../../docs/specification/07_ventilation.md#61-物理合否)。未達なら次手法→フォールバックへ進む（最終的に合格すれば計算自体は成功）。ログ規約の正本は [`solver_logging.md`](solver_logging.md)
  - 任意 `simulation.tolerance.pressure_flow_linear_limit` [Pa]（小差圧の線形化切替、既定 `1e-10`）、`fan_smoothing_width` [Pa]（ファン tanh 幅、既定 `1e-6`）
  - `enable=false` および `fixed_flow` / `vol` 指定枝は、Ceres 残差・最終 `flow_rate` とも同一規則で扱う
- 熱の移流では \(\rho c_p \dot V\) を使って \([W]\) に変換します
- 湿度（絶対湿度 \(x\)）の移流では、\(\rho \dot V\) により **質量流量 \([kg/s]\)** に変換して扱います（\(\rho\) は乾燥空気密度の近似）
- 濃度（\(c\)）の移流は、old_vtsim 互換として **体積流量 \([m^3/s]\)** ベースで扱います（\(\dot V/V\) が \([1/s]\) になるため）

---

### 3. 壁モデルで壊れやすい点

式と展開規則は [仕様 第八章](../../docs/specification/08_thermal.md)（RC は表 8-1、応答係数は §5）です。改修時は次を確認してください。

- RC の層容量は層の両端節点へ 1/2 ずつ配る。層中心に節点を置く応答係数の生成とは容量配置が異なり、同じ層入力でも過渡応答は一致しない
- 応答係数は面積当たり。面積は温度項に一度だけ掛け、熱流履歴（既に W）には掛けない
- 自動生成で `sum_c > 0.9999` のとき定常 U 値へ切り替える分岐（`surface_response.py`）は蓄熱を失う。閾値を変えるときは仕様・実装・テストを同時に直す。`test_surfaces_response_conduction.py` の `test_auto_response_coefficients_falls_back_to_steady_state_when_sum_c_near_1` は閾値前後の網羅や過渡応答の一致までは保証しない

---

### 4. ソルバ（線形系）のポイント

熱計算は基本的に線形方程式 \(A\,T=b\) を解きます。

- **直接法（Sparse）**での解法を採用
- 性能のため、係数行列のパターン/分解をキャッシュし、必要時に再構築します
- 改修時に壊れやすいのは以下:
  - **符号**（枝の向き、熱流の正方向、RHSへ移項する符号）
  - **単位**（per m² / 面積込み、\[W]と\[W/m²]の混在）
  - **既知/未知温度の扱い**（calc_t=false の既知温度項は RHS に吸収される）

---

### 5. 湿度・濃度

- 湿度は Eigen::SparseLU の直接法で解く（Gauss–Seidel ではない）。移流の密度は乾き空気の定数で、温湿度依存の密度は使わない。規範は [仕様 第九章](../../docs/specification/09_moisture.md)
- 濃度は、ゼロ容量節点を代数式として消去したあと、有限体積の連立系を指数で厳密に進める（`concentration_exponential.cpp`。30 節点以下は密行列の指数、超えたら Krylov 法）。規範は [仕様 第十章](../../docs/specification/10_concentration.md)

### 6. 参考

- 入力の項目: [raw_config_fields.md](raw_config_fields.md)、展開規則: [builder_json.md](builder_json.md)
- 空調の電力モデル（CRIEPI・RAC 等）の背景と文献: [acmodel_overview.md](acmodel_overview.md)、規範は [仕様 第十二章](../../docs/specification/12_power.md)
- 利用者向けの背景: [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md)
- C++ テスト: `solver/tests_cpp/README.md`
