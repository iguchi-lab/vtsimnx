### 計算モデルの物理・数学メモ（VTSimNX）

> **実装説明** — 改修時に壊れやすい **符号・単位・離散化・安定性** の注意点です。式と規範は [仕様書](../../docs/specification/README.md)、解き方の数学は [数値解法の数学](../../docs/math/README.md)、物理の背景は [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md) です。

計算ループの位置づけは [`simulation_loops.md`](simulation_loops.md)、壁モデルの規範は [仕様 第八章](../../docs/specification/08_thermal.md) を参照してください。

---

### 1. 基本：ネットワークの熱収支

熱ネットワークはノード温度 $T$ を未知数とし、各ノードで熱収支を組み立てます（内部は [W] ベース）。

```mermaid
flowchart TB
    G["伝導・対流<br/>q = G (Ts − Tt)"] --> BAL["ノード熱収支"]
    Q["heat_generation [W]"] --> BAL
    ADV["移流 ṁ cp (Tup − Tdown)"] --> BAL
    BAL --> SOL["A T = b"]
```

- **伝熱（conductance）**: $q = G\,(T_s - T_t)$ （ $G$: [W/K]）
- **発熱（heat_generation）**: $q$ を外力として加える（[W]、スカラー/時系列）
- **移流（advection）**: 換気の質量流量により $q = |\dot m| c_p (T_{up} - T_{down})$。 $\dot m = \rho_0 \dot V r$ で、r は移流の密度比 `advection_density_ratio`（既定の質量流量収支では風上の $\rho(T)/\rho_0$、体積収支と指定風量では 1）

どの項が「右辺（既知）」に入り、どの項が「係数行列（未知温度）」に入るかは **calc_t の有無**で変わります。

---

### 2. 単位の約束（特に混ざりやすい点）

- solver内部の熱収支は **\[W]**
- RC法（層分割）:
  - 伝熱ブランチ `conductance`: **\[W/K]**（builderが面積込みで生成）
  - 層ノードの `thermal_mass`: **\[J/K]**

換気（風量）の単位について（重要）:

```mermaid
flowchart LR
    IN["入力 vol / q_max<br/>m³/s"] --> B["builder<br/>換算しない"]
    B --> S["solver FlowRateMap<br/>m³/s"]
    S --> T["熱移流 ρ₀cpV̇r → W"]
    S --> X["湿気移流 ρ₀V̇r → kg/s"]
    S --> C["濃度移流 基準により V̇ または V̇r"]
```

- 入力の `vol` / fan の `q_max` / `q1` は **m3/s**（正本: [`../../docs/units.md`](../../docs/units.md)）
- builder は風量を **換算しない**（そのまま solver JSON へ渡す）
- 換気回路網の **C++ solver 内部**が扱う風量は常に **体積流量 $\dot V$ [m³/s]** です
  - `ventilation_branches[].vol`（`fixed_flow` / `has_prescribed_vol`）も solver 入力時点では [m³/s]
  - `FlowRateMap` は体積流量 [m³/s]。`FlowBalanceMap` と `ventilationTolerance` の単位も [m³/s] だが、既定（`ventilation_balance` 省略＝`"mass"`）の中身は **質量流量の収支を ρ₀ で割った値** $\Sigma\dot m/\rho_0$ です。`"volume"` のときだけ体積流量の収支になります（[仕様 第七章 §2.2](../../docs/specification/07_ventilation.md#22-質量流量収支)）
  - Newton 法と減衰 LM の内部残差目標は[換気仕様 §6.3](../../docs/specification/07_ventilation.md#63-通常解法の試行)による。
  - 物理合否は各 calc_p ノードで $|balance| \le ventilationTolerance + ventilation\_relative \cdot \sum_j |Q_{ij}|$ （`ventilation_relative` 未指定時は 0、従来どおり絶対値のみ）。規範は[仕様 第七章 §6.1](../../docs/specification/07_ventilation.md#61-物理合否)。未達なら次手法→フォールバックへ進む（最終的に合格すれば計算自体は成功）。ログ規約の正本は [`solver_logging.md`](solver_logging.md)
  - 任意 `simulation.tolerance.pressure_flow_linear_limit` [Pa]（小差圧の線形化切替、既定 `1e-10`）、`fan_smoothing_width` [Pa]（ファン tanh 幅、既定 `1e-6`）
  - `enable=false` および `fixed_flow` / `vol` 指定枝は、求解時の残差・最終 `flow_rate` とも同一規則で扱う
- 熱の移流では $\rho_0 \dot V r c_p$ を使って [W] に変換します
- 湿度（絶対湿度 $x$）の移流では、同じ $\rho_0 \dot V r$ により **乾き空気の質量流量 [kg/s]** に変換して扱います。熱・湿気・空調の処理熱量で別々に密度を評価しないでください
- 濃度（ $c$）の移流は `simulation.concentration_basis` で選びます。省略時の `per_volume` は風上の実体積流量、`mixing_ratio` は $\dot m/\rho_0$ を使います（[仕様 第十章 §1](../../docs/specification/10_concentration.md#1-適用範囲及び単位)）

---

### 3. 壁モデルで壊れやすい点

式と展開規則は [仕様 第八章](../../docs/specification/08_thermal.md)（RC は表 8-1）です。改修時は次を確認してください。

- RC の層容量は層の両端節点へ 1/2 ずつ配る。

---

### 4. 線形方程式で壊れやすい点

熱計算は、流量と運転状態を固定した線形方程式 $A\,T=b$ を疎行列の直接法で解きます。分解の選び方と再利用は [線形方程式](../../docs/math/05_linear_algebra.md) です。改修時は次を確認してください。

- **符号**：枝の向き、熱流の正方向、右辺へ移項する符号。`thermal_direct_build.cpp` の行と、同時求解（`dry_coupling.cpp`）の行では、符号の向きが逆になる項がある
- **単位**：単位面積あたりと面積込み、[W] と [W/m²] の混在
- **既知・未知の扱い**：`calc_t=false` の既知温度の項は右辺に入る
- **対称性**：空調の行を入れた行列は、非ゼロの配置が対称でも値は非対称。配置だけを見て Cholesky 分解を使わない

---

### 5. 湿度・濃度

- 湿度は Eigen::SparseLU の直接法で解く（Gauss–Seidel ではない）。移流は換気計算で受理した質量流量をそのまま使い、湿気の側で密度を評価し直さない。規範は [仕様 第九章](../../docs/specification/09_moisture.md)
- 濃度は、ゼロ容量節点を代数式として消去したあと、有限体積の連立系を指数で厳密に進める（`concentration_exponential.cpp`。30 節点以下は密行列の指数、超えたら Krylov 法）。規範は [仕様 第十章](../../docs/specification/10_concentration.md)

### 6. 参考

- 入力の項目: [raw_config_fields.md](raw_config_fields.md)、展開規則: [builder_json.md](builder_json.md)
- 空調の電力モデル（CRIEPI・RAC 等）の背景と文献: [acmodel_overview.md](acmodel_overview.md)、規範は [仕様 第十二章](../../docs/specification/12_power.md)
- 利用者向けの背景: [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md)
- C++ テスト: `solver/tests_cpp/README.md`
