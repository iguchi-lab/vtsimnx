### builder入力JSON（raw_config）の正本

この文書は `app/builder` が受け取る **生JSON（raw_config）** のフィールド定義です。初めて書く人向けの説明ではありません。意味と最小例は [`../../docs/ai_input_guide.md`](../../docs/ai_input_guide.md)、読み順は [`../../docs/README.md`](../../docs/README.md) です。

builder は raw_config を **正規化/展開**して、C++ solver が読める形式（`simulation/nodes/ventilation_branches/thermal_branches`）へ変換します。

- 計算順: [`simulation_overview.md`](simulation_overview.md)
- ループ図解: [`simulation_loops.md`](simulation_loops.md)
- 物理背景: [`theory_basics.md`](theory_basics.md)

---

### 1. 全体像（raw → solver用）

```mermaid
flowchart TD
    RAW["raw_config"] --> W["apply_typical_year_warmup"]
    W --> P["parse_all"]
    P --> S["process_surfaces<br/>壁・日射・放射"]
    S --> A["process_aircons<br/>空調ノード・送風枝"]
    A --> C["process_capacities<br/>thermal_mass → capacity"]
    C --> V["validate_dict_with_warnings"]
    V --> OUT["solver_config<br/>simulation / nodes / branches"]
```

処理の流れ（概念）:

- `apply_typical_year_warmup(raw)`（任意）
  - `simulation.warmup.start`（`MM-DD`）があるとき、典型年のその日以降を前年として全時系列の先頭に付ける
  - ソルバは伸ばした `index` で積分する。`run_calc` の結果 DataFrame は評価期間（元の `index`）に戻す
- `parse_all(raw)`
  - `simulation` / `nodes` / `ventilation_branches` / `thermal_branches` / `surfaces` / `aircon` を読み取る
  - `nodes` には自動で `{"key":"void"}` が先頭に追加される
  - `key` のコメント記法（`||`）やチェーン展開（`A->B->C`）を処理
- `process_surfaces(...)`（任意）
  - `surfaces` から層ノード＋熱ブランチ（日射/放射含む）を生成して `nodes/thermal_branches` に追加
- `process_aircons(...)`（任意）
  - `aircon` から aircon ノード＋換気ブランチを生成して `nodes/ventilation_branches` に追加
- `process_capacities(...)`（任意）
  - `thermal_mass` を持つノードから capacity ノード/ブランチを生成し、元ノードの `thermal_mass` を削除
- `validate_dict_with_warnings(...)`
  - **未知フィールドの削除**、**type推定**、**必須フィールドチェック**、**重複keyのリネーム**等を行う

---

### 2. トップレベル構造（raw_config）

builder が期待するトップレベルは概ね以下です:

```mermaid
flowchart LR
    B["builder"] --- SIM["simulation"]
    SIM --- N["nodes"]
    N --- VB["ventilation_branches"]
    VB --- TB["thermal_branches"]
    TB --- SF["surfaces?"]
    SF --- AC["aircon?"]
    AC --- HS["heat_source?"]
    HS --- HU["humidity_source?"]
```

- `builder`（任意）: builderオプション
- `simulation`（必須）: 時間刻み等
- `nodes`（必須）: 室/外気などのノード定義
- `ventilation_branches`（必須だが空OK）: 換気ブランチ定義
- `thermal_branches`（必須だが空OK）: 熱ブランチ定義
- `surfaces`（任意）: 壁/床/天井/ガラス等（builderが展開）
- `aircon`（任意）: 空調設定（builderが展開）
- `heat_source`（任意）: 発熱（人体/機器等の顕熱）設定（builderが `thermal_branches` の `heat_generation` に変換）
- `humidity_source`（任意）: 発湿源（加湿器/人体等の水蒸気発生）（builderが `ventilation_branches` の `humidity_generation` に変換）

最小例（表面・空調なし）:

```json
{
  "simulation": {
    "index": {"start": "2000-01-01T00:00:00", "end": "2000-01-01T01:00:00", "timestep": 3600, "length": 2},
    "tolerance": {"ventilation": 1e-6, "thermal": 1e-6, "convergence": 1e-6}
  },
  "nodes": [
    {"key": "室", "type": "normal", "t": 20.0},
    {"key": "外部", "type": "normal", "t": 0.0}
  ],
  "ventilation_branches": [],
  "thermal_branches": []
}
```

`tolerance.thermal` は後方互換の代表値です。用途別に分けたい場合は任意キーを追加できます。

| キー | 単位 | 用途 |
|---|---|---|
| `thermal` | （代表値） | 未指定の用途別キーへコピー。従来どおり必須 |
| `aircon_temperature` | K | 空調ON/OFFの温度差判定 |
| `thermal_balance` | W | 熱収支RMSEの合否 |
| `thermal_linear_residual` | 相対 | DirectT の `max\|Ax-b\| / max(1,\|b\|)` 判定 |
| `aircon_restart_band` | K | 停止後の再起動ヒステリシス床。有限の非負値を明示すると全時間ステップで固定し、0で床なし。未指定時は通常暖房0.1、その他0.01 |
| `coupling_pressure` | Pa | 連成反復の圧力変化の停止判定。未指定・0以下は `convergence` |
| `coupling_temperature` | K | 連成反復の温度変化の停止判定。未指定・0以下は `convergence` |
| `coupling_humidity` | kg/kg | 連成反復の湿度変化の停止判定。未指定・0以下は `convergence` |

---

### 3. `builder` オプション

優先順位（いずれも `None`/未指定はスキップ）:

1. 関数引数 / API の `add_*`・`surface_layer_method` など（明示指定のみ）
2. `raw_config["builder"]` 内の同名キー
3. `raw_config` トップレベルの同名キー
4. 既定値（`surface_layer_method="rc"`, `response_method="arx_rc"`, 各 `add_*=true` など）

重要: 関数引数の既定は「未指定 = `None`」です。`"rc"` を明示した場合は JSON の `"response"` に上書きされません。

#### 3.1 `surface_layer_method`（全surface一括の壁モデル指定）

```json
{
  "builder": {
    "surface_layer_method": "rc"
  }
}
```

- `"rc"`: RC法（デフォルト）
- `"response"`: 応答係数法（CTF, `response_conduction`）

互換としてトップレベルに `"surface_layer_method"` を置くことも許可されています。

#### 3.1.1 builder の処理ON/OFF（raw_configだけで再現したい場合）

`builder` では、builder の自動展開処理を **raw_config内でON/OFF**できます。
（API からフラグを渡す場合は、API側の指定が優先されます。）

```json
{
  "builder": {
    "add_surface": true,
    "add_surface_solar": true,
    "add_surface_nocturnal": true,
    "add_surface_radiation": true,
    "add_surface_radiation_exclude_glass": false,
    "add_aircon": true,
    "add_capacity": true,
    "add_moisture_capacity": true
  }
}
```

各フラグの意味:

- `add_surface`: `surfaces` の展開を行うか
- `add_surface_solar`: `surfaces` の日射処理を行うか（`add_surface=true` のときに有効）
- `add_surface_nocturnal`: `surfaces` の夜間放射（長波放射）処理を行うか（`add_surface=true` のときに有効）
- `add_surface_radiation`: `surfaces` の室内放射処理を行うか（`add_surface=true` のときに有効）。対象は `key` の左側（室内側）のノード。外気など右側だけの端点の屋外側は含めない
- `add_surface_radiation_exclude_glass`: 室内放射対象から `part="glass"` を除外するか（`add_surface_radiation=true` のときに有効、既定 `false`）
- `add_aircon`: `aircon` の展開を行うか
- `add_capacity`: `thermal_mass` から熱容量ノード/ブランチを生成するか
- `add_moisture_capacity`: `moisture_capacity` から材料側湿気容量ノード（`<key>_mx`）を生成するか
  - `true`（既定）: 展開前に当該ノードへ `calc_x=True` を立てたうえで `<key>_mx` を生成。空調ノードは `supplyX` 固定境界のため `calc_x` は付けない
  - `false`: 湿気容量を**無効化**する（`moisture_capacity` / `moisture_capacity_unit` のどちらか一方でもあれば両方除去し、`calc_x` 強制も `_mx` 展開もしない。室ノードへ直接載せた別モデルにもしない）

詳細は [`moisture_network_phase1.md`](moisture_network_phase1.md)。

#### 3.2 応答係数の自動生成方法（CTF）

`layer_method="response"` で `surface.response` を省略した場合、builder は `layers` から CTF係数を自動生成します。

```json
{
  "builder": {
    "response_method": "arx_rc",
    "response_terms": 6
  }
}
```

- `response_method`:
  - `"arx_rc"`（既定）: RC連鎖（状態数＝層数）をそのままARX化（次数＝層数）
  - `"modal_expsum"`: 離散系をモード分解して **指数項（λ^k）の和**で近似し、`response_terms` 個に縮約してARX化
- `response_terms`:
  - `"modal_expsum"` のときに効く「項数（次数）」です（未指定なら層数相当）
  - **正の整数のみ**受理（`bool`・非整数 float・`<=0` はエラー）
  - `resp_a_* / resp_b_*` の長さは `response_terms+1`
  - `resp_c_*` の長さは `response_terms`

互換としてトップレベルに `"response_method"` / `"response_terms"` を置くことも許可されています。
`response_method` / `response_terms` も `surface_layer_method` と同様に、未指定（`None`）のときだけ JSON を読みます。

---

### 4. `key` の特殊記法（重要）

builder は `key` 文字列にいくつかの記法を持ちます。

#### 4.1 インラインコメント（`||`）

`"A->B||説明"` のように書くと、`key` は `"A->B"` として解釈し、`comment` フィールドへ `"説明"` を格納します。

#### 4.2 ノードの複合キー（`&&`）

`nodes` の `key` は `"A&&B"` のように書くと **複数ノードに展開**されます（同一設定を複数ノードに適用したいとき用）。

#### 4.3 ブランチのチェーン展開（`A->B->C`）

`ventilation_branches` と `thermal_branches` の `key` は `"A->B->C"` のように書くと **連続する2本**に分解されます。

- `"A->B->C"` → `"A->B"` と `"B->C"`

#### 4.4 `void` ノードと省略

- `void` ノードは builder が自動追加します（`nodes` に自分で書かない）
- ブランチの端点は空文字を許し、空文字は `void` として扱われます
  - 例: `"->外部"` は `"void->外部"`

---

### 5. 時系列（スカラー or 配列）

builder / validation は、時系列になり得るフィールドを **`simulation.index.length` に正規化**します。

| 入力 | 結果 |
|------|------|
| スカラー（および 0 次元 NumPy） | `length` まで展開（またはスカラーのまま残すフィールドあり ※） |
| 長さ 1 の配列 | `length` まで broadcast |
| 長さ `length` の配列 | そのまま受理 |
| その他の長さ（空含む） | **エラー**（途中から直前値を使い続ける事故を防ぐ） |

※ `p` / `t` / `vol` / `enable` / `beta` などは、スカラー指定を巨大化回避のためスカラーのまま残すことがあります。配列で渡した場合は上表どおり長さ検査します。
配列要素はフィールドに応じて **number** または **bool** であることを要求します（文字列数値や `enable: [1]` はエラー）。

代表的な対象フィールド:

- ノード: `p`, `t`, `x`, `c`, `beta`, `w`, 空調の `pre_temp` / `mode`
- 換気枝: `vol`, `humidity_generation`, `dust_generation`, `enable`
- 熱枝: `heat_generation`, `enable`
- 表面: `solar`, `nocturnal` / `night_radiation`（スカラー可）

`ventilation_branches[].eta`（除去効率）は **スカラーのみ**（solver が `double` スカラーしか受理しないため）。

実務的には:

- まずスカラーで作る
- 必要な項目だけ配列にする（巨大JSON回避）
- 配列にするなら **必ず `length` か 1** にする

---

### 6. `simulation`

主に以下を使います:

- `simulation.index.start/end`: ISO形式推奨
- `simulation.index.timestep`: 秒
- `simulation.index.length`: ステップ数
- `simulation.tolerance.*`: 収束閾値
- `simulation.warmup.start`: 助走開始日（`MM-DD`）。典型年のこの日以降を先頭に付けてから解く。例: `"12-15"`。地盤の `spinup` とは別で、建物側の初期状態を評価開始より前から積分する

`warmup.start` は評価開始より後の暦日にする（1/1開始なら 12/15）。`index` にその月日が含まれない期間（1月だけ等）はエラー。助走後の `warmup.steps` / `eval_start` / `eval_length` は builder が埋める。

`calc_flag` は builder が自動設定します（入力で省略してOK）。

反復上限・連成・ログ・風圧（任意。builder は検証して計算用 JSON へ引き継ぐ）:

| キー | 型・範囲 | 既定 | 意味 |
|---|---|---|---|
| `iteration.max_inner` | 正の整数 | 100 | 内側連成の反復上限 |
| `iteration.max_coupling` | 正の整数 | `max_inner` | 連成反復の上限 |
| `iteration.max_aircon_control` | 正の整数 | `max_inner` | 空調制御の外側反復の上限 |
| `max_inner_iteration` 等 | 正の整数 | — | 旧形式。`iteration` があれば `max_inner` は `iteration` を優先。`max_coupling_iteration`・`max_aircon_control_iteration` は `iteration` の同名値より後に読まれ上書きする |
| `coupling.moisture_enabled` | bool | true | 換気・熱・湿気の3回路網連成 |
| `coupling.temperature_relaxation` | (0,1] | 1.0 | 温度Picard緩和の上限（振動時はさらに下げる） |
| `coupling.humidity_relaxation` | (0,1] | 1.0 | 湿度の緩和係数 |
| `coupling.latent_relaxation` | (0,1] | 0.5 | 潜熱フィードバックの緩和 |
| `coupling.latent_coupling_mode` | `disabled` / `from_phase_change` / `from_humidity_change`（0/2/1） | `disabled` | 潜熱→熱。`from_humidity_change` は非推奨（警告） |
| `coupling.latent_absolute_tolerance_w` / `latent_relative_tolerance` | 非負 | 1.0 W / 1e-3 | 潜熱源の収束 `\|ΔQ\| ≤ abs + rel·max(\|Q_old\|,\|Q_new\|)` |
| `coupling.moist_enthalpy_enabled` | bool | false | 換気移流・空気蓄熱・空調処理を湿り空気エンタルピーで解く |
| `coupling.humidity_solver_tolerance` | 正 | 1e-9 | 湿気の直接法の残差許容 |
| `coupling.humidity_solver_max_iter` | 正の整数 | — | 廃止予定。直接法のため無視（警告） |
| `log.verbosity` | 0〜3 | 1 | 0 silent、1 normal、2 verbose、3 debug |
| `wind_pressure_nodes` | 文字列配列 | 未指定 | 風圧継続の対象とする固定圧ノード。未指定なら行き止まり除去前の `calc_p=false` 全ノード、空配列で無効 |

`wind_pressure_nodes` の継続処理は、外壁の固定圧が前時刻の受理値から跳躍して通常の圧力求解が不合格のときだけ働く（[仕様書 第七章](../../docs/specification/07_ventilation.md)）。

補足（濃度/湿度）:

- **`simulation.calc_flag.c`**: 濃度計算（c）の全体ON/OFF
- **`nodes[].calc_c`**: ノード単位の更新ON/OFF（`true` のノードだけが `concentration_c` 出力対象にもなる）
- 同様に、湿度は `simulation.calc_flag.x` と `nodes[].calc_x` の組み合わせで制御します

---

### 7. `nodes`

代表的なフィールド:

- `key`（必須）: ノード名（`void`は禁止）
- `t` / `p` / `x` / `c`（任意）: 初期値または時系列
- `calc_t` / `calc_p` / `calc_x` / `calc_c`（任意）: 計算対象フラグ
- `type`（solver形式では必須）: `"normal"`, `"capacity"`, `"aircon"` など
  - builderの raw_config では省略されることがありますが、solver側の parser では `nodes[].type` を必須として扱います（builder/validation が `normal` を補完する前提）。

濃度計算で使う追加フィールド:

- `beta`（任意）: **沈着係数 \([1/s]\)**（スカラー or 配列）
  - `calc_flag.c=true` かつ `calc_c=true` のノードで、濃度 \(c\) の一次減衰（沈着）として使用します。
  - `beta=0` の場合は沈着なし（流入・流出・生成のみ）

#### 7.1 熱容量の付与（`thermal_mass`）

ノードに `thermal_mass`（\[J/K]）を持たせると、builder が以下を自動生成します:

- 容量ノード: `"{key}_c"`（`type="capacity"`, `calc_t=false`, `ref_node=元ノード`）
- 容量ブランチ: `"{key}_c->{key}"`（`subtype="capacity"`, `conductance=thermal_mass/timestep`）

このとき元ノードの `thermal_mass` は削除されます。

---

### 8. `ventilation_branches`

solver側の parser では **以下が必須**です:

- `key`
- `type`
- `source`
- `target`

builder の raw_config では `key` 記法（`A->B` / `->外部` 等）から `source/target` が補完されることがありますが、
**solver形式の JSON を直接書く場合は必ず明示してください**。

代表:

- `fixed_flow`: `vol`（流量）を指定
- `simple_opening`: `alpha`, `area`
- `gap`: `a`, `n`
- `fan`: `p_max`, `q_max`, `p1`, `q1`
- `pressure_loss`: `area` + (`k_total` **または** `friction_factor`, `length`, `diameter`)
  - 任意で `zeta_total` を加算可能
  - `k_total` 未指定時は `k_total = friction_factor * length / diameter + zeta_total` で内部計算
  - 互換入力として `lambda`（= `friction_factor`）も受け付け

理論背景（圧力差-流量の考え方）は `docs/theory_basics.md` の「換気回路網の基礎」を参照。

湿度/濃度計算で使う追加フィールド（任意）:

- `humidity_generation`（任意）: **発湿量 \([kg/s]\)**（スカラー or 配列）
  - ブランチの `target` ノードへ水蒸気生成項として加算されます（空気移動が無くても生成項だけ入れたい場合、`void->{room}` の `fixed_flow` に `vol=0` として付与する運用が可能です）
- `dust_generation`（任意）: **発塵量 \([count/s]\)**（スカラー or 配列）
  - ブランチの `target` ノードへ濃度の生成項として加算されます（同様に `vol=0` の `void->{room}` ブランチに付与可能）
- `eta`（任意）: **除去効率 \([-]\)**（**スカラーのみ**）
  - 濃度計算で、流入側の寄与に \((1-\eta)\) として適用されます（フィルタ等）
  - 注意: 現状の実装では **濃度（c）のみに適用**されます（湿度xには適用しません）
  - 時系列 `eta` は builder / solver とも未対応です

---

### 9. `thermal_branches`

solver側の parser では **以下が必須**です:

- `key`
- `type`
- `source`
- `target`

builder の raw_config では `key` 記法（`A->B` / `->外部` 等）から `source/target` が補完されることがありますが、
**solver形式の JSON を直接書く場合は必ず明示してください**。

代表:

- `conductance`
  - `conductance`（\[W/K]）を直接指定
  - 互換: `u_value`（\[W/m2/K]）と `area`（\[m2]）があれば `conductance=u_value*area` に正規化
- `heat_generation`
  - `heat_generation`（\[W]、スカラーor配列）
- `response_conduction`（CTF）
  - `area` が必須（係数が per m² のため）
  - 係数の書式は `docs/thermal_response_factor.md` を参照

理論背景（熱回路網、伝導/対流/放射）は `docs/theory_basics.md` の「熱回路網の基礎」を参照。

---

### 9.1 `heat_source`（発熱: 人体/機器など）

`heat_source` は **入力の発熱量（顕熱）**を、solver が理解できる `thermal_branches` の `heat_generation` に変換するための補助入力です。

- **対流成分**: `void->{room}` の `heat_generation`（\[W]）として追加
- **放射成分**: その room に属する `surfaces` がある場合は `void->{surface_node}` へ **面積按分**して追加  
  （`surfaces` が無い場合は `void->{room}` へまとめて追加）
  - 各表面への放射配分には長波吸収率（`epsilon` を優先、互換で `eta` も可。既定 `0.9`）を掛ける

例:

```json
{
  "heat_source": [
    {
      "key": "LD_人体",
      "room": "LD",
      "generation_rate": [100.0, 200.0, 150.0],
      "convection": 0.50,
      "radiation": 0.50
    }
  ]
}
```

フィールド:

- `key`（任意）: ログ/コメント用途（重複しても可）
- `room`（必須）: 対象室ノード（`nodes[].key`）
- `generation_rate`（必須）: 発熱量（\[W]、スカラー or 配列）
- `convection` / `radiation`（任意）: 比率（0..1）
  - 両方未指定: convection=1, radiation=0
  - 片方のみ指定: 残りは 1-指定値

---

### 10. `surfaces`（builder展開）

`surfaces` を書くと、builder が層ノード/熱ブランチ/日射/放射などを生成して `nodes/thermal_branches` に追加します。

代表フィールド:

- `key`（必須）: `"室->外部"` のような2端子
- `part`（必須）: `"wall" | "floor" | "ceiling" | "glass"`  
  （互換: `"window"` も受理し、内部では `"glass"` として扱います。前後空白・大文字小文字も正規化されます）
- `area`（必須）
- `layers`（任意）: `lambda`（熱伝導率 [W/(m·K)]）, `t`（厚さ **[m]**）, `v_capa`（体積熱容量 **[J/(m³·K)]**）
  - `t` を mm で渡すと熱容量が約1000倍になるので [m] で指定すること。
  - 追加: RC法（`layer_method="rc"`）では層ごとに特殊指定も可能
    - `air_layer: true`
      - 中空層として扱い、`thermal_resistance`（または `r_value` / `r`）から
        `conductance = area / thermal_resistance` を生成
      - `t` を指定した場合は中心ノード（空気層）を追加し、熱容量
        `area * t * air_v_capa`（`air_v_capa` 省略時 1200 J/m3K）を設定
      - この場合、熱抵抗は両側に 1/2 ずつ配分され、内部2本の伝導ブランチで表現
    - `ventilated_air_layer: true`
      - 通気層として扱い、3ノード（両端 + 中心）を構成
      - `alpha_c1` / `alpha_c2` で両端-中心の対流ブランチ、`alpha_r` で両端の放射ブランチを生成
      - 中心ノードの熱容量は `area * t * air_v_capa`（`air_v_capa` 省略時は 1200 J/m3K）
- `u_value`（任意）: `layers` が無い場合の簡略伝熱
- `alpha_i/alpha_o`（任意）: 内外表面の対流熱伝達率
- `layer_method`（任意）: `"rc"` or `"response"`（未指定なら builder の `surface_layer_method` が入る）
- `solar`（任意）: 日射取得 [W/m²]（スカラー or 時系列）
- `nocturnal` / `night_radiation`（任意）: 夜間放射 [W/m²]（スカラー or 時系列。`nocturnal` 推奨）
- `epsilon`（任意）: 長波放射率（夜間放射・室内放射で使用）
- `eta` / `SCR` / `SCC`（任意）: 日射吸収・配分割合（ガラス透過日射など）。小文字 `scr` / `scc` も受理
- `scr_distribution`（任意）: `"simheat"` のみ（省略時と同じ）。`A*solar*SCR` を床50%・その他50%に分け、群内を面積×吸収率で按分して合計を保存する。受熱面 `eta` を再度掛ける旧配分は選べない（[`surface_usage.md`](../../docs/surface_usage.md)）
- `whole_window_u`（任意、正）: 両側表面抵抗を含む窓全体の熱貫流率 [W/(m²·K)]。`part="glass"` だけで使え、`u_value`・`layers`・`response` との併用はエラー。窓本体の抵抗を `1/U − 1/alpha_i − 1/alpha_o`（`alpha_i`・`alpha_o` の既定は総合熱伝達率 1/0.11・1/0.04）とし、正でなければエラー。室内長波放射枝は生成しない（[`envelope_rating.md`](../../docs/envelope_rating.md)）
- `a_capacity`（任意）: 表面熱容量まわりの係数（RC 展開で使用）
- `response_method` / `response_terms`（任意）: 当該 surface だけ応答係数生成を上書き
- `comment`（任意）

HTTP `/run` や `prepare_raw_config()` 経由でも、上記の既知フィールドは strip されません（未定義キーだけ除去）。`ac_spec` / `heat_source` / `humidity_source` の内部キーも同じ扱いです。計算せずに検査する場合は `POST /validate`、展開だけ見る場合は `POST /build` を使います。

RC/CTFの詳細は以下:

- RC法: `docs/thermal_rc.md`
- 応答係数法: `docs/thermal_response_factor.md`

日射・放射の背景説明は `docs/theory_basics.md` の「日射・放射の基礎」を参照。

---

### 11. `aircon`（builder展開）

`aircon` を書くと、builder が aircon ノードと換気ブランチ（2本）を生成して `nodes/ventilation_branches` に追加します。

**特徴（遠隔 set）**: `set` と `in`/`out` は同一空間である必要はありません。  
エアコンが設置されていない室（例: LDK）を `set` にし、実機の吸込・吹出を別空間（例: 階間）に置く構成をサポートします。階間→LDK などの別換気・熱結合があれば、遠隔空間の温度を制御できます。詳細は [`aircon_control_overview.md`](aircon_control_overview.md) 冒頭を参照。

代表フィールド（概略）:

- `key`（必須）: airconノード名として使われる
- `set`（必須）: **温度制御の対象ノード**（設定温度で拘束する室）
- `outside`（必須）: 外気ノード
- `pre_temp`（必須）: 目標温度（スカラー/配列）
- `model`（任意）: エアコンモデル種別。`CRIEPI` / `RAC` / `DUCT_CENTRAL` / `LATENT_EVALUATE`。**未指定時は RAC**
- `mode`（必須）: 運転モード（時系列）
- `ac_spec`（任意）: 能力・電力・風量などの仕様JSON。モデル別の形は `docs/aircon_spec_reference.md` を参照。制御用最低能力は `ac_spec.min_process.{heating,cooling}` [kW]（未指定時は `0.1×Q.rtd`、無ければ `0.1×Q.max`）
- `vol`（任意）: 固定風量（未指定時は既定値）。`p_max` などが無いときの既定
- `vol_zero`（任意）: 熱処理負荷が 0 のときの循環風量 [m³/s]（DUCT_CENTRAL）。未指定は 0。換気用の下限風量に使う
- `p_max` / `p1` / `q1` / `q_max`（任意）: 揃っていれば固定風量の代わりにファン枝を作る。`vol` はファン枝に書かない
- `area` / `k_total`（任意）: ファン時の空調→吹出つなぎ（`pressure_loss`）。省略時は `area=0.05`、`k_total=1`
- `in`/`out`（任意）: 吸込/吹出ノード（省略時は `set`）。`set` と異なってよい（遠隔 set）
- `control_mode`（任意）: `temperature_priority`（既定）/ `humidity_priority` / `temperature_humidity` / `ideal_room_load`。各方式は [`aircon_room_humidity_modes.md`](../../docs/aircon_room_humidity_modes.md)
- `pre_rh`（任意）: 室RH目標 [%]。温度優先では未達評価のみ。湿度優先・温湿度満足・`ideal_room_load` の冷房時は必須
- `max_overcooling`（任意）: 湿度優先の許容過冷却幅 [K]、既定2.0、有限の非負値
- `min_coil_temperature`（任意）: 冷却コイル最低温度 [℃]、既定5.0、0〜20。BF・Ao/Afでは温度優先にも適用
- `reheat_cop`（任意）: 温湿度満足の再熱COP、既定1.0、正

---

### 11.0 `heat_recovery_vent`（builder展開）

`heat_recovery_vent` を書くと、builder が給気ノード（`type=hrv`）・排気ジャンクションと、給気/排気の換気枝 4 本を追加します。

ポート（いずれも既存 `nodes[].key`）:

| ポート | 意味 | 個別キー | 短縮形 |
|---|---|---|---|
| OA | 外気取入 | `oa`（別名 `outdoor`） | `outdoor` |
| SA | 給気先 | `sa`（別名 `out`） | `room` |
| RA | 還気元 | `ra`（別名 `in` / `return` / `room` / `set`） | `room` |
| EA | 排気先 | `ea`（別名 `exhaust_out`） | `outdoor` |

- 短縮: `outdoor` + `room` → `oa=ea=outdoor`, `sa=ra=room`
- 個別: `oa`/`sa`/`ra`/`ea` を別ノードにできる

その他フィールド:

- `key`（必須）: 給気ノード名（排気側は `{key}_exhaust`）
- `recovery`（任意）: `sensible`（顕熱）または `total`（全熱）。既定 `sensible`
- `eta_t`（任意）: 温度交換効率 0..1（既定 0.7）
- `eta_x`（任意）: 湿度交換効率 0..1（`total` 時。既定 0.6。`sensible` では 0 固定）
- `vol`（任意）: 固定風量 [m³/s]（給気・排気とも）。PQ 未指定時の既定は 150/3600
- `supply` / `exhaust`（任意）: それぞれ `{p_max,p1,q1,q_max}`。**両方そろえる**と固定風量の代わりにファン PQ。片方だけはエラー（ポート名ではない）
- `area` / `k_total`（任意）: ファン時のつなぎ `pressure_loss`（省略時 `area=0.05`, `k_total=1`）

展開トポロジ:

```
OA ──► {key}(HRV給気境界) ──► SA
RA ──► {key}_exhaust       ──► EA
```

物理式（給気境界）:

- \(T_\mathrm{sa}=T_\mathrm{oa}+\eta_t(T_\mathrm{ra}-T_\mathrm{oa})\)
- 全熱時のみ \(x_\mathrm{sa}=x_\mathrm{oa}+\eta_x(x_\mathrm{ra}-x_\mathrm{oa})\)

出力系列: `hrv_sensible_heat` / `hrv_latent_heat` [W]（有効風量は \(\min(Q_\mathrm{sa},Q_\mathrm{ea})\)）。

利用者向けの解説・入力例は [`../../docs/heat_recovery_vent.md`](../../docs/heat_recovery_vent.md) を参照。

---

### 11.1 `humidity_source`（発湿源: 加湿器/人体など）

`humidity_source` は raw_config の補助入力で、builder が **`ventilation_branches[].humidity_generation`** に変換します。
（solver 形式の JSON を直接書く場合は `ventilation_branches` に `humidity_generation` を直接書いてOKです。）

例:

```json
{
  "humidity_source": [
    {"key": "加湿器", "room": "室A", "generation_rate": [0.0, 0.001, 0.0]}
  ]
}
```

フィールド:

- `key`（任意）: ログ/コメント用途
- `room`（必須、推奨）: 対象室ノード（`nodes[].key`）
- `target_node`（任意）: `room` の別名。API 正規化時に `room` へコピーする
- `generation_rate`（必須）: 発湿量 \([kg/s]\)（スカラー or 配列）
- 旧形式（dict）: `{ "名前": { "set": "室A", "mx": ... } }` も list へ正規化する

注意:

- `calc_flag.x` が `true` のときに意味があります（湿度計算OFFなら出力にも反映されません）

---

### 13. solver 出力（artifact: schema.json + *.f32.bin）

solver は `artifact_dir` に **schema（キー配列）** と **時系列バイナリ（float32 little-endian）**を出力します。

代表的な系列:

- 換気ネットワーク:
  - `vent_pressure`: ノード圧力
  - `vent_flow_rate`: ブランチ風量
- 熱ネットワーク:
  - `thermal_temperature` / `thermal_temperature_capacity` / `thermal_temperature_layer`
  - `thermal_heat_rate_*`: 各種熱流量カテゴリ
- 湿度・湿気移動:
  - `humidity_x`: 絶対湿度 \(x\)（`calc_x=true` のノード、キー順は昇順）
  - `humidity_flux`: 各換気ブランチの湿気移動量（kg/s, 水分基準）
- 濃度・物質移動:
  - `concentration_c`: 濃度 \(c\)（`calc_c=true` のノード、キー順は昇順）
  - `concentration_flux`: 各換気ブランチの汚染物質移動量（流量×濃度）
- エアコン:
  - `aircon_sensible_heat`: 顕熱処理量 [W]
  - `aircon_latent_heat`: 潜熱処理量 [W]
  - `aircon_power`: 消費電力 [W]
  - `aircon_cop`: COP


### 12. validationの挙動（知っておくと便利）

- **未知フィールドは警告して削除**（タイプミス検知のため）
- ブランチ `key` が重複した場合:
  - solver側はエラーにします
  - builder validation は `(...01)` のようにリネームして回避します（`source/target`は保持）
- 時系列配列の長さ不一致は **エラー**（§5 参照）。solver に短い配列を渡して「直前値保持」になる経路は意図的に塞いでいます

#### 12.1 `enable` の既定値（ブランチの有効/無効）

`ventilation_branches[].enable` / `thermal_branches[].enable` は **省略すると既定で有効（true）**です。

- boolean: `true/false`（スカラーのまま保持し、巨大化を避ける）
- array<boolean>: 時系列。長さは `simulation.index.length` または 1（broadcast）。それ以外はエラー


