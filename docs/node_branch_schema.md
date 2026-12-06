# ノード／枝の早見表

`nodes` / `ventilation_branches` / `thermal_branches` / `aircon` の主要キー一覧です。

意味と組み立て順は [入力JSONの組み立て](ai_input_guide.md)、実行コードは [クイックスタート](builder_input_quickstart.md) です。項目の定義が必要なときだけ [builder 入力正本](../engine/docs/builder_json.md) を見てください。

## 最小形

キー確認用の一室モデルです。意味は [入力JSONの組み立て](ai_input_guide.md) を見てください。

```json
{
  "builder": {},
  "simulation": {
    "index": {
      "start": "2026-01-01 01:00:00",
      "end": "2026-01-02 00:00:00",
      "timestep": 3600,
      "length": 24
    }
  },
  "nodes": [
    { "key": "外部", "t": 5.0 },
    { "key": "室1", "calc_t": true, "t": 20.0, "v": 30.0, "thermal_mass": 36216.0 }
  ],
  "ventilation_branches": [
    { "key": "外部->室1", "source": "外部", "target": "室1", "type": "fixed_flow", "vol": 0.008333 },
    { "key": "室1->外部", "source": "室1", "target": "外部", "type": "fixed_flow", "vol": 0.008333 }
  ],
  "thermal_branches": [
    { "key": "外部->室1", "source": "外部", "target": "室1", "type": "conductance", "conductance": 50.0 }
  ]
}
```

`vol` の単位は **m3/s** です（上例は約 30 m3/h）。単位正本: [`units.md`](units.md)。
`surfaces` / `aircon` / `heat_source` は、この最小形が動いてから追加するのが安全です。

## 共通ルール

- **`key` は識別子**: 同一セクション内で原則ユニークにしてください。重複する場合は末尾にナンバリング（例: `A->B(2)`）などで区別します。
- **時系列の指定**: 多くの値は「定数」または「時系列（配列）」で指定できます。
  - **定数**: `number`（例: `t: 20.0`）
  - **時系列**: `number[]`（例: `t: [20.0, 20.1, ...]`）
  - 時系列対応フィールドでは、配列長は **`simulation.index.length` または 1** です。長さ 1 は全時刻に展開され、その他の長さ（空配列を含む）はエラーになります。型や対象フィールドの詳細は [builder入力仕様 §5](../engine/docs/builder_json.md) を参照してください。
- **単位は明示**: 下の表の単位に合わせて入力してください。

## Nodes（ノード）

ノードは「室」「外部」「容量」「表面」「空調」など、状態量（圧力/温度/湿度/濃度）を持つ点です。

### Nodes: キー一覧

| key | 意味 | 型 | 単位/備考 |
|---|---|---:|---|
| `key` | ノード名 | string | 必須 |
| `type` | ノードタイプ | string | 例: `normal`, `layer`, `capacity`, `aircon` |
| `subtype` | サブタイプ | string | 例: `"surface"`, `"internal"` |
| `ref_node` | 参照ノード | string | 参照先の `nodes[].key` |
| `comment` | コメント | string | 任意 |
| `calc_p` | 圧力を未知数として解く | bool | 任意 |
| `calc_t` | 温度を未知数として解く | bool | 任意 |
| `calc_x` | 絶対湿度を未知数として解く | bool | 空調ノードは吹出湿度の固定境界としてfalse |
| `calc_c` | 濃度を未知数として解く | bool | 任意 |
| `p` | 圧力 | number \| number[] | Pa |
| `t` | 温度 | number \| number[] | ℃ |
| `x` | 絶対湿度 | number \| number[] | kg/kg' |
| `c` | 濃度 | number \| number[] | - |
| `pre_temp` | エアコン設定温度 | number \| number[] | ℃ |
| `pre_rh` | 空調の室RH評価・制御目標 | number \| number[] | %、0より大きく100以下。下記参照 |
| `v` | 気積 | number | m3 |
| `beta` | 沈着・一次減衰率 | number \| number[] | 1/s |
| `thermal_mass` | builder が展開する総熱容量 | number | J/K、空気分を含めて指定 |
| `moisture_capacity` | builder が展開する付加湿気容量 | number | 既定は J/(kg/kg')。下記参照 |
| `moisture_capacity_unit` | 湿気容量の入力単位 | string | `"J/(kg/kg')"` または `"kg/(kg/kg)"` |

`pre_rh` は `aircon[].pre_rh` でも指定できる。温度優先では室RH未達の評価だけに用いる。
湿度優先・温湿度満足では室RHの制御目標とするが、室湿度を直接固定する指定ではない。
境界条件・能力判定との関係は[空調湿度ガイド](aircon_humidity_control.md)を参照する。

### Nodes: 例

```json
{
  "nodes": [
    { "key": "外部", "t": [5.0, 5.1, 5.2] },
    { "key": "室1", "calc_t": true, "t": 20.0, "v": 30.0, "thermal_mass": 36216.0 }
  ]
}
```

## Ventilation branches（換気ブランチ）

換気ブランチは、空気の流れ（風量）や圧力差に関する接続です。

### Ventilation branches: キー一覧

| key | 意味 | 型 | 単位/備考 |
|---|---|---:|---|
| `key` | ブランチ名 | string | 必須（重複時はナンバリング推奨） |
| `source` | ソースノード | string | `nodes[].key` |
| `target` | ターゲットノード | string | `nodes[].key` |
| `type` | ブランチタイプ | string | 例: `simple_opening`, `gap`, `fan`, `fixed_flow`, `pressure_loss` |
| `subtype` | サブタイプ | string | 任意（空文字など） |
| `h_from` | 出発点高さ | number | m（各ノードの圧力基準面からの高さ。基準面を統一する） |
| `h_to` | 到達点高さ | number | m（各ノードの圧力基準面からの高さ。基準面を統一する） |
| `enable` | 有効フラグ | bool \| bool[] | 任意 |
| `comment` | コメント | string | 任意 |
| `alpha` | 流量係数 | number | - |
| `area` | 面積 | number | m2 |
| `a` | 隙間流量係数 | number | m3/(s·Pa^(1/n)) |
| `n` | 隙間の指数（式では逆数を使用） | number | - |
| `p_max` | 最大静圧 | number | Pa |
| `q_max` | 最大風量 | number | **m3/s**（単位正本: [`units.md`](units.md)） |
| `p1` | 点の静圧 | number | Pa |
| `q1` | 点の風量 | number | **m3/s** |
| `vol` | 風量 | number \| number[] | **m3/s**（builder も換算しない。例: 30 m3/h → `30/3600`） |
| `k_total` | 圧損係数（合成） | number | `pressure_loss` 用 |
| `friction_factor` | 摩擦係数 λ | number | `pressure_loss` 用 |
| `length` | 要素長 | number | m, `pressure_loss` 用 |
| `diameter` | 水力直径 | number | m, `pressure_loss` 用 |
| `zeta_total` | 局所損失係数合計 | number | `pressure_loss` 用（任意） |
| `eta` | 除塵効率 | number | - |
| `humidity_generation` | 発湿源 | number \| number[] | kg/s（正本: [`units.md`](units.md)） |
| `dust_generation` | 発塵源 | number \| number[] | モデル依存（濃度単位に合わせる） |

### Ventilation branches: 例

```json
{
  "ventilation_branches": [
    { "key": "外部->室1", "source": "外部", "target": "室1", "type": "fixed_flow", "vol": 0.008333 }
  ]
}
```

## Thermal branches（熱ブランチ）

熱ブランチは、熱の伝達（コンダクタンス）や発熱などの接続です。

### Thermal branches: キー一覧

| key | 意味 | 型 | 単位/備考 |
|---|---|---:|---|
| `key` | ブランチ名 | string | 必須（重複時はナンバリング推奨） |
| `source` | ソースノード | string | `nodes[].key` |
| `target` | ターゲットノード | string | `nodes[].key` |
| `type` | ブランチタイプ | string | 例: `conductance`, `heat_generation` |
| `subtype` | サブタイプ | string | 例: `convection`, `conduction`, `radiation`, `solar_gain` |
| `enable` | 有効フラグ | bool \| bool[] | 任意 |
| `comment` | コメント | string | 任意 |
| `conductance` | コンダクタンス | number | W/K |
| `u_value` | 面積当たり熱コンダクタンス | number | W/(m2・K)、`conductance = u_value * area` |
| `area` | 面積 | number | m2 |
| `heat_generation` | 発熱源 | number \| number[] | W |

### Thermal branches: 例

```json
{
  "thermal_branches": [
    { "key": "外部->室1", "source": "外部", "target": "室1", "type": "conductance", "conductance": 50.0 }
  ]
}
```

## Aircon（builder入力）

`aircon` は空調機ノードと吸込・吹出の換気枝へ展開される。ここで指定するキーは、
展開後の `type="aircon"` ノードへ直接与えるフィールドとは区別する。

| key | 意味 | 型 | 単位/備考 |
|---|---|---:|---|
| `key` | 空調機名。展開後の空調ノード名 | string | 必須 |
| `set` | 温度制御対象ノード | string | 必須。`nodes[].key` |
| `in` | 吸込ノード | string | 省略時は `set` |
| `out` | 吹出ノード | string | 省略時は `set` |
| `outside` | 外気状態の参照ノード | string | 必須。`nodes[].key` |
| `pre_temp` | 要求設定温度 | number \| number[] | ℃ |
| `pre_rh` | 室RHの評価・制御用設定値 | number \| number[] | %。温度優先では任意、湿度優先・温湿度満足・`ideal_room_load` の冷房時は必須 |
| `control_mode` | 室温・室湿度の制御方式 | string | `temperature_priority`（既定）/ `humidity_priority` / `temperature_humidity` / `ideal_room_load` |
| `max_overcooling` | 湿度優先の許容過冷却幅 | number | K、既定2.0、有限の非負値 |
| `min_coil_temperature` | 冷却コイルの最低温度 | number | ℃、既定5.0、0〜20 |
| `reheat_cop` | 温湿度満足の再熱COP | number | 既定1.0（電気ヒーター）、正 |
| `mode` | 運転モード | string \| number[] | `OFF` / `HEATING` / `COOLING` / `AUTO` 等 |
| `model` | 能力・COPモデル | string | `RAC` / `CRIEPI` / `DUCT_CENTRAL` 等 |
| `vol` | 固定風量の初期値 | number \| number[] | m³/s。PQ指定時はファン枝へ書かれない |
| `vol_zero` | 停止・熱処理負荷0時の循環風量 | number | m³/s、`DUCT_CENTRAL`。未指定は0（ファン停止） |
| `ac_spec` | 機器性能 | object | `Q`, `P`, `P_fan`, `V_inner`, `V_outer` 等 |
| `p_max`, `p1` | ファンPQの静圧 | number | Pa。4点を一組で指定 |
| `q_max`, `q1` | ファンPQの風量 | number | m³/s。4点を一組で指定 |
| `area`, `k_total` | 空調機から吹出への接続圧損 | number | PQ時。既定は0.05 m²、1 |

`p_max`, `p1`, `q1`, `q_max` は全部を指定した場合だけPQ方式となる。一部だけの指定は入力エラーである。
PQ方式ではbuilderが空調機ノードの `calc_p=true` と全体の圧力計算フラグを設定する。
指定しない場合は固定風量方式となり、builderは `in → 空調機` と `空調機 → out` の両方を
同じ循環向きの `fixed_flow` とする。`DUCT_CENTRAL` の負荷追従、最低能力とPQの条件は
[全館空調の風量制御](duct_central_airflow_control.md)を参照する。

## 物理的な意味と符号

- 換気流量は `source → target` を正とする。負値では上流・下流が入れ替わる。`gap` は `Q = sign(Δp) * a * abs(Δp)**(1/n)` であり、`a` は開口率ではない。
- 圧力計算は `calc_p=true` の節点で**体積流量**収支を解く。温度依存密度を用いた厳密な可変密度質量保存とは区別する。固定流量だけの室でも、利用者が給排気の収支をそろえる。
- `v` だけでは熱容量 branch は生成されない。上例の `thermal_mass=36216` J/K は `1.2 * 1006 * 30` の空気熱容量である。家具等を含める場合は総量を指定する。
- builder の `moisture_capacity` は材料側の追加節点へ展開される。既定単位の値は `2.5e6` J/kg で除して内部容量へ変換する。solver_config の同名フィールドは内部単位であり、raw 入力と混同しない（[単位系](units.md)）。
- 伝導出力は `G*(T_source-T_target)`。移流出力は `ρ*cp*Q*(T_source-T_target)`（湿り空気モードではエンタルピー差）で、下流節点への温度差に基づく寄与である。伝導と同じ反対称の節点流入・流出として単純に加算しない。
- `heat_generation` と `humidity_generation` は target への生成率。濃度 `c` は発生率と整合する濃度基準を選ぶ。

## よくあるミス

- **`source` / `target` に存在しないノード名**を入れる
- **配列長がシミュレーション長と合っていない**（例: 8760 なのに 24 要素）
- **単位誤り**（`vol` / `q_max` / `q1` を m3/h のまま入れる等。正本は [`units.md`](units.md)）
- **PQの4点を一部だけ指定する**、またはPQ方式なのに圧力計算を無効にする
