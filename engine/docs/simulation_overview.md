### シミュレーション全体の概略（VTSimNX）

[CLIとソルバ単体の入力・出力](../../docs/local_execution.md) ・ [HTTPの要求と応答](api_reference.md) ・ [物理モデルと数値解法](../../docs/calculation_guide.md)

> **実装契約** — 使い方は [ドキュメント案内](../../docs/README.md)。入力の意味は [入力JSONの組み立て](../../docs/ai_input_guide.md)。

入力 → builder → solver → 出力の流れと、1タイムステップ内で何をどの順に計算するかの概要です。

**ループの入れ子・図解の正本**は [`simulation_loops.md`](simulation_loops.md) です（外側 / 内側 / 空調の3段階を mermaid で整理）。

---

### 1. 入力と builder の役割

#### 1.1 入力JSONの2層

- **raw_config（builder入力）**: `app/builder` が受け取る生JSON
  - `surfaces` / `aircon` / `heat_source` / `humidity_source` / `occupants` など「書きやすい入力」を含む
- **solver_config（solver入力）**: C++ solver が読む正規化済みJSON
  - 主要キーは `simulation` / `nodes` / `ventilation_branches` / `thermal_branches`

builder は raw_config を正規化・展開して solver_config を作ります。
（詳細は `docs/builder_json.md`）  
建築環境工学の背景は [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md) を参照してください。

---

### 2. solver の計算フラグ（calc_flag）

`simulation.calc_flag` により、計算する物理量をON/OFFします。

- `p`: 圧力（換気回路網）
- `t`: 温度（熱回路網）
- `x`: 絶対湿度（湿気移流＋発湿）
- `c`: 濃度（粒子等、移流＋発塵＋沈着）

注: builder は入力内容に応じて `calc_flag` を自動設定します（未指定でもOK）。

各計算対象の式と規範は [仕様書](../../docs/specification/README.md) の各章です。

---

### 3. 1タイムステップの処理順（概略）

1ステップの大枠は次の通りです（ログや収束判定のため一部ループ構造になっています）。

連成の規範は [仕様 第六章](../../docs/specification/06_coupling.md)、全体像は [建築環境工学の基礎 §0](../../docs/building_environment_engineering_basics.md) です。

#### 3.0 入れ子の俯瞰

```mermaid
flowchart TB
    subgraph outer["外側ループ（空調が安定するまで）"]
        inner["内側連成<br/>圧力・熱・（湿気）"]
        aircon["空調評価<br/>風量 / ON-OFF / 能力 / 吹出湿度"]
        inner --> aircon
        aircon -->|再計算| inner
    end
    props["時変プロパティ"] --> outer
    outer -->|Accept| conc["濃度 c"]
    conc --> out["結果出力"]
```

詳細図は [`simulation_loops.md`](simulation_loops.md)。

#### 3.1 反復の外枠

- **圧力＋熱（＋条件により湿気）を内側連成で収束**
- **（湿度内側連成OFF時）湿度 x を 1 ステップ更新**
- **エアコン制御（必要なら外側ループを再計算）**
- **（エアコン制御完了後）濃度 c を 1 ステップ更新**
- **結果出力（artifact）**

補足（連成範囲の考え方）:

- 湿度内側連成が OFF のとき、湿度 $x$・濃度 $c$ は **圧力/熱の収束判定には入りません**（まずは「圧力＋熱」を収束させ、その確定流量で x を更新し、最後に c を更新する方針）。
- 湿度内側連成が ON（既定）のときは、内側反復の収束判定に $x$ （および潜熱フィードバック有効時は潜熱）も含まれます。詳細は [`simulation_loops.md`](simulation_loops.md) / [`moisture_network_phase1.md`](moisture_network_phase1.md)。
- 湿度はエアコン入力（`X_in/X_ex`）に関わるため **エアコン制御の前**に更新し、濃度はエアコン制御に影響しない想定のため **エアコン制御の後**に更新します。

#### 3.2 詳細（タイムステップ内）

**人体発熱の状態管理**　[people.h](../solver/core/people.h) の `RunScope` が計算ごとに人数系列・配分先・移流方式を保持します。`StepScope` は自動温度帯の試算前に当該時刻の熱源を加え、時刻を抜けるときに除きます。顕熱を「切片 − 係数 × 室温」で表し、人数や上下限の変化で係数が変わると `slopeRevision()` を更新します。切片だけの変更では縮約係数を更新する必要はありません。湿り空気方式では室に全熱を与え、表面に配分した顕熱を室側から差し引きます。


1. **ネットワーク更新（時変プロパティ）**
   - ノード/ブランチの時系列（`t`, `x`, `c`, `beta`, `vol`, `humidity_generation`, `dust_generation` など）を当該ステップ値へ更新
   - 入力配列長は builder validation で `simulation.index.length`（または長さ1の broadcast）に揃える。不一致は実行前にエラー
   - スケジュール配列の `index=0` は **開始時刻 (1/1 0:00)〜1:00 の状態**として扱い、`timestep=0` の計算に使う
2. **圧力計算（換気回路網, `p`）**
   - `pressureCalc=true` のとき、圧力を解き、各換気ブランチの流量（体積流量）を更新
3. **熱計算（熱回路網, `t`）**
   - `temperatureCalc=true` のとき、換気流量（移流）も取り込んで温度を解く
4. **圧力-熱（＋湿気）連成の収束判定**
   - 有効な状態量の変化が許容誤差以下になるまで内側反復
   - 条件を満たす計算では、2〜3 を順に解く前に、圧力・温度（湿度の影響がある場合は湿度も）を Newton 法で同時に解く。検査に合格しなければ順に解く方法へ戻る（[仕様 第六章 §4.4](../../docs/specification/06_coupling.md#44-圧力温度湿度の同時求解)）
5. **湿度計算（`x`）**
   - 内側連成 ON なら内側で更新済み。OFF なら外側で換気流量と `humidity_generation` を使って 1 回更新
6. **エアコン制御**
   - 設定温度/モードに基づきON/OFF等を更新し、必要なら熱計算側を再計算
   - 湿度計算が有効な場合、エアコンモデルへの入力湿度（`X_in/X_ex`）はノードの `current_x` を優先し、取得できない場合は警告してJIS条件へフォールバック
   - 潜熱計算方式は `ac_spec.latent_method` で選択（温度優先の既定は `rh95`。吹出が飽和を超える場合は、方式を切り替えず追加の凝縮として扱う）
   - 能力上限判定は顕熱のみではなく、**全熱（顕熱+潜熱）**で実施
   - ON/OFF判定、fixed-row、処理熱量、能力上限超過時の設定温度補正の詳細は `docs/aircon_control.md` を参照
7. **濃度計算（`c`）**
   - エアコン制御が完了した後に、換気流量・`dust_generation`・沈着率 `beta`・除去効率 `eta` を用いて 1 ステップ更新
8. **出力**
   - `schema.json`（キー配列）と、各系列の `*.f32.bin`（float32 little-endian, timestep-major）を出力

---

### 4. 出力（artifact）の概要

出力は `artifact_dir` にまとまります。

- `schema.json`: 出力系列（series）と各系列の `keys`（並び順）
- `*.f32.bin`: 各系列の時系列バイナリ（float32）

代表的な湿度/濃度・空調系列:

- `humidity_x`: `calc_x=true` のノードの絶対湿度 $x$
- `humidity_flux`: 各換気ブランチの湿気移動量（kg/s, 水分基準）
- `concentration_c`: `calc_c=true` のノードの濃度 $c$
- `concentration_flux`: 各換気ブランチの汚染物質移動量（流量×濃度）
- `aircon_sensible_heat` / `aircon_latent_heat`: エアコンごとの顕熱/潜熱処理量
- `aircon_operating_mode`: エアコンごとの運転結果（0 停止、1 暖房、2 冷房）

出力する系列と列は `simulation.output_selection` で絞れます（[output_selection.md](../solver/output/output_selection.md)）。全系列は [仕様 第十三章 §5](../../docs/specification/13_output.md#5-主要出力) にあります。

（系列名・ファイル名は `output.json` の `result_files` でも参照できます）

---

### 5. エアコンモデル（acmodel）の位置づけ

エアコンの COP/電力推定は `acmodel` が担当します。

- 入力: ノード温度・外気温度・（必要なら）絶対湿度・要求能力・風量
- 出力: COP と消費電力（およびログ）

詳細は `docs/acmodel_overview.md` を参照してください。
