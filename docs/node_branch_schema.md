# ノード／枝の早見表

`nodes` / `ventilation_branches` / `thermal_branches` / `aircon` の最小形・共通ルール・注意点です。キーの一覧は自動生成の [項目一覧](../engine/docs/raw_config_fields.md) にあります。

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
- **単位は明示**: [項目一覧](../engine/docs/raw_config_fields.md) の単位に合わせて入力してください。単位の正本は [`units.md`](units.md)。

## Nodes（ノード）

ノードは「室」「外部」「容量」「表面」「空調」など、状態量（圧力/温度/湿度/濃度）を持つ点です。

### Nodes: キー一覧

キー・型・単位・説明の一覧は自動生成の [項目一覧 nodes[]](../engine/docs/raw_config_fields.md#nodemodel) を参照してください。
`type=aircon` の `pre_temp` は必須である。省略はエラー（全時刻 20°C にはしない）。OFF 時刻の配列内 NaN のみ 20°C。

`pre_rh` は `aircon[].pre_rh` でも指定できる。温度優先では室RH未達の評価だけに用いる。
湿度優先・温湿度満足では室RHの制御目標とするが、室湿度を直接固定する指定ではない。
境界条件・能力判定との関係は[空調湿度ガイド](aircon.md)を参照する。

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

キー・型・単位・説明の一覧は自動生成の [項目一覧 ventilation_branches[]](../engine/docs/raw_config_fields.md#ventilationbranchmodel) を参照してください。
`humidity_source_type` は任意の発湿分類（`vapor_injection` / `room_evaporation` / `external_source`）。未指定は `vapor_injection`。湿りエンタルピー方式でのみ発湿エンタルピーに反映する（仕様第八章 §4）。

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

キー・型・単位・説明の一覧は自動生成の [項目一覧 thermal_branches[]](../engine/docs/raw_config_fields.md#thermalbranchmodel) を参照してください。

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

キー・型・単位・既定の一覧は自動生成の [項目一覧 aircon[]](../engine/docs/raw_config_fields.md#airconmodel)、機器性能 `ac_spec` は [項目一覧 ac_spec](../engine/docs/raw_config_fields.md#acspecmodel) と [空調制御の実装契約 §10](../engine/docs/aircon_control.md#10-ac_spec-リファレンス) を参照してください。
`pre_temp` は必須である。省略はエラー（全時刻 20°C にはしない）。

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
