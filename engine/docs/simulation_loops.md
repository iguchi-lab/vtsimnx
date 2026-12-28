# 計算ループ構成（図解）

> **実装説明** — 計算順序・収束判定・緩和・物理範囲・受理検査の規範は [仕様 第六章](../../docs/specification/06_coupling.md)。この文書は入れ子のループを図で示し、関数・ファイル・ログに対応付けます。値や条件を変えるときは仕様とコードを直します。

実装の正本は `engine/solver/simulation_runner.cpp` 周辺です。入れ子のループを図で見るための文書です。空調の詳細は [aircon_control.md](aircon_control.md) です。

---

## 1. レイヤの入れ子（全体）

VTSimNX の計算は次の入れ子です。

```mermaid
flowchart TB
    subgraph RUN["ラン全体"]
        direction TB
        TS["タイムステップ t = 0 … N-1"]
        subgraph STEP["1 タイムステップ"]
            direction TB
            PROP["時変プロパティ更新<br/>nodes / branches / aircon.pre_temp"]
            OUT["外側ループ<br/>圧力・熱・湿気・空調"]
            CONC["濃度 c 更新"]
            ART["結果書き出し"]
            PROP --> OUT --> CONC --> ART
        end
        TS --> STEP
    end
```

| レイヤ | 実装の入口 | 何が変わるまで回るか |
|---|---|---|
| ラン | `vtsimnx_app` のステップループ（入出力と呼出しのみ） | 全時刻 |
| 1 ステップ | `simulation::advanceTimestep()` | 1 回。時変プロパティ・熱容量ノード温度・空調プリセットを反映し、外側ループ後に確定温度を保持 |
| 外側ループ | `runSimulation()` | 空調状態（ON/OFF・能力・風量・吹出湿度）が安定 |
| 内側連成 | `runInnerCoupling()` | 圧力・温度（＋条件により湿度・潜熱）が収束 |
| 空調評価 | `runAirconIteration()` | 1 回評価。変化があれば外側をやり直し |

---

## 2. パイプライン（入力 → 出力）

```mermaid
flowchart LR
    RAW["raw_config<br/>JSON"] --> BLD["Python builder"]
    BLD --> SOL["solver_config<br/>JSON"]
    SOL --> CPP["C++ solver"]
    CPP --> ART["artifact<br/>schema + *.f32.bin"]
    CPP --> MET["output.metrics"]
```

builder の役割は [`builder_json.md`](builder_json.md)、フラグは `simulation.calc_flag`（`p` / `t` / `x` / `c`）。

---

## 3. 1 タイムステップの骨格

`runSimulation()` の外側構造です。

```mermaid
flowchart TD
    A["初期状態キャプチャ<br/>heat_source 分離 / 潜熱持ち越し"] --> B["外側ループ開始"]
    B --> C["内側連成 runInnerCoupling"]
    C --> D{"humidityCouplingActive?"}
    D -->|No| E["runDecoupledHumidityStep<br/>x ON 時のみ湿気を1回更新"]
    D -->|Yes| F["内側で既に x 更新済<br/>decoupled は即 return（更新なし）"]
    E --> G["runAirconIteration"]
    F --> G
    G --> H{"AirconIterationAction"}
    H -->|Accept| I{"採用状態の共通受理検査"}
    H -->|Recompute*| B
    I -->|OK| J["濃度更新 → 結果構築"]
    I -->|NG・上限未満| B
    I -->|NG・上限| K["CouplingMaxIterations"]
```

`runSimulation()` は、通常暖房の再起動幅再試行（仕様 第十一章 §2.3）と、温度優先 DUCT_CENTRAL の逆モード吹出 OFF 再試行（§2.5）があるとき、時間段階開始状態を保存して `runTimestepAttempt()` を包みます。どちらも無いときは直接 1 回だけ実行します。暖房・冷房の設定温度を分ける AUTO（仕様 第十一章 §2.6）では、その前に全対象機を止めた試算を 1 回行い、開始状態へ戻してから運転方向を固定して本計算に入ります。

要点:

- **`calc_flag.x=true` かつ `coupling.moisture_enabled=true`** のとき、湿気を内側で更新し、連成反復が必要な場合は湿度変化を収束判定に含めます。
- **`calc_flag.x=true` かつ `coupling.moisture_enabled=false`** のとき、`runDecoupledHumidityStep` は外側ループの各周で 1 回更新します。それ以外は即 return します。
- **濃度 `c`** は外側 Accept と共通受理検査の後、`calc_flag.c` が有効な場合に 1 回だけ更新します（空調判定には使いません）。

---

## 4. 外側ループ（空調制御ループ）

空調の特徴として、`set_node`（制御対象）と吸込・吹出空間を分離した**遠隔 set**（エアコン未設置室の温度制御）をサポートします。詳細は [`aircon_control.md`](aircon_control.md) 冒頭。

上限は `maxAirconControlIterations > 0` ならその値、それ以外は `maxInnerIterations` です（内部定数名）。`maxCouplingIterations` にはフォールバックしません。空調状態が上限までに安定しない場合は `AirconMaxIterations`、空調状態は安定しても採用状態の共通受理検査が上限まで通らない場合は `CouplingMaxIterations` で終了します。

湿度制御のDUCT_CENTRALでは、物理受理検査を通った運転点から有限個の別風量候補を試します。
前時刻の成立風量は初期値として利用し、温湿度達成時は探索を打ち切ります。初期値の温度領域逸脱・
内側連成上限・混合出口の過飽和は、同じ時刻開始蓄積量から最大風量へ一度戻して再試算します。
各候補に既存の制御反復上限を適用し、候補切替は最大 `8 × 空調台数` 回に別途制限します。
時間段階の開始蓄積量は全候補で共通です。探索中の温度領域逸脱・内側連成上限は理由を記録し、
直前の成立状態へ戻して候補から除外します。圧力・湿度・熱の個別求解エラー、非有限温度、
最大風量での初期点・選定点の失敗は例外終了します。数値的な候補除外は物理的実現不能を意味しません。
逆流混合を含む吹出プレナムが過飽和になる試算も除外します。プレナム凝縮を未実装のためであり、
水分を削除してRHだけを補正する処理は行いません。
選定点を再求解して受理検査を通すまで、履歴確定・出力は行いません。
`最終状態整合` は出力対象の各時刻に1回だけ記録し、候補ごとには記録しません。

```mermaid
flowchart TD
    A["前タイムステップの運転状態を初期値にする"] --> B["空調状態を固定して<br/>圧力・熱・湿気を収束"]
    B --> C["全空調機を一括評価<br/>runAirconIteration"]
    C --> D{"状態変更あり?"}
    D -->|Yes| E["ON/OFF・能力制限・風量・吹出湿度を更新"]
    E --> B
    D -->|No| V{"採用状態の共通受理検査"}
    V -->|OK| F["タイムステップ確定<br/>→ 濃度 → 出力"]
    V -->|NG・上限未満| B
```

再計算理由の優先順位（ビットフラグ `AirconRecomputeReason`）:

```mermaid
flowchart LR
    O["OnOffChanged"] --> C["CapacitySetpointChanged"]
    C --> F["AirflowChanged"]
    F --> H["SupplyHumidityChanged"]
    H --> A["Accept"]
```

| アクション | 典型トリガ |
|---|---|
| `RecomputeForControl` | ON/OFF 変化 |
| `RecomputeForCapacity` | 実効設定温度の能力制限補正 |
| `RecomputeForFlow` | DUCT_CENTRAL の `fixed_flow` 補正（処理熱確定後） |
| `RecomputeForSupplyHumidity` | 吹出絶対湿度のみ変化 |
| `Accept` | 上記なし |

メトリクスの読み方は [`aircon_control.md` §3.2](aircon_control.md#32-実装の呼出順) と [計測値の一覧](api_reference.md#計測値-resultmetrics) を参照。

---

## 5. 内側連成（圧力・熱・湿気）

`runInnerCoupling()` の 1 反復です。下の図は逐次法です。条件を満たすと、図の前に同時求解の候補を試します（§5.0）。

```mermaid
flowchart TD
    S["composeHeatSources<br/>scheduled + humidityLatent"] --> P["圧力解（p）"]
    P --> T["熱解（t）<br/>流量移流を含む"]
    T --> X{"humidityCouplingActive?"}
    X -->|Yes| H["湿気解（x）+ 緩和"]
    X -->|No| L
    H --> L{"latentCouplingActive?"}
    L -->|Yes| LH["潜熱 heat_source 更新<br/>updateTrialLatent"]
    L -->|No| D
    LH --> D["Δp / ΔT / Δx / ΔQlatent 評価"]
    D --> J{"収束?"}
    J -->|Yes| OK["内側終了"]
    J -->|No・上限未満| S
    J -->|上限| ERR["CouplingMaxIterations"]
```

### 5.0 同時求解の候補

適用条件と受理の規範は [仕様 §4.4](../../docs/specification/06_coupling.md#44-圧力温度湿度の同時求解)、環境変数と不採用の理由は [解法の自動選択](auto_hvac.md) です。

```mermaid
flowchart TD
    M["selectInnerTrialMode<br/>1周目、または境界が変わった周"] --> Q{"対象の計算か"}
    Q -->|No| SEQ["逐次法（上の図）"]
    Q -->|Yes| N["tryPrediction<br/>圧力・温度（湿度は消去）を Newton 法で同時に解く<br/>ダクト機は速度比も含める"]
    N --> V{"全節点の収支検査に合格?"}
    V -->|Yes| AC["候補を採用し、湿気の更新と収束判定へ"]
    V -->|"No（縮約 PTX で速度比を含めた場合）"| F["速度比を固定して再試行"]
    F -->|合格| AC
    F -->|不合格| SEQ
    V -->|No| SEQ
```

| 段階 | 実装 |
|---|---|
| 解法の選択 | `coupled_solver::selectedMode`（`core/coupled_solver_policy.cpp`） |
| 周ごとの試行の可否 | `selectInnerTrialMode`・`initializeNewtonTrial`（`simulation_inner_coupling.cpp`） |
| 時刻ごとの試行と休止 | `AutoHvac`（`core/auto_hvac.h`）、`simulation::advanceTimestep` |
| 求解と候補の検査 | `tryPrediction`（`core/coupled_solver.cpp`）。数式は [PTX 行列](../../docs/math/03_ptx.md) |
| 速度固定での再試行 | `tryCoupledPrediction`（`simulation_inner_coupling.cpp`） |
| 速度比まで解けた候補で先行増風・速度補正を省く | `evaluateFanTrial` の `projectedFan`（`simulation_inner_coupling.cpp`） |
| 集計 | `metrics.auto_hvac`（[計測値の一覧](api_reference.md#計測値-resultmetrics)） |

#### 縮約系の節点対応と試行値の寿命

PT・PTX の熱行列は `CoupledAssembly::vertexAtRow` の先頭 `nt` 行に連成して解く温度を、後続行に消去する壁温を置きます。各群の節点順は元のグラフ順です。逆引きの `row` と換気側の温度行 `ti` は構造を組み直すときに決めます。係数だけを更新するときもこの対応で熱源を読み直します。

| 段階 | 保持する値と使い方 |
|---|---|
| 時刻開始 | 全節点の絶対湿度と含水率を一度に保存し、再試行時も積分の起点を保ちます。 |
| 内側反復開始 | `CouplingSnapshot` に差分判定・緩和用の値を保存します。湿度は計算節点と空調節点を記録し、比較・緩和の時点で `humiditySolveNode` を判定します。湿り空気密度を圧力計算に使う場合は固定境界も記録し、最終差分に含めます。 |
| 試行と検査 | PTX は湿度とコイルの応答を試行ごとに評価します。壁温は逐次法では熱求解内、PT・PTX では `checkFull` で復元します。共通の `thermalRowResidual` で元の熱行列の各行を検査し、連成系では移流・潜熱などの補正を加えて判定します。 |
| 棄却と確定 | 棄却した Newton 候補の温度はグラフに書き込みません。検査を通った直接解は壁温も含めて反映し、結露・吸放湿や時刻末の収支検査で参照できる状態にします。時刻の確定には外側の制御と受理検査も必要です。 |

#### 縮約した連成系の評価と確定

1. `Model::build` は機器、熱収支行、制御行の順に準備し、最後に壁温を消去します。湿度は各候補の圧力・温度・風量に依存するので、候補を評価する中で求めます。
2. 圧力と温度を同時に更新する減衰探索では、規格化した質量残差と熱残差の大きい方が小さくなることを求めます。湿度が密度に影響しない PTX では、質量残差だけで改善の余地がなくなれば、その候補の水分求解を省けます。密度を湿度と連成する場合や圧力だけを補正する場合には、この省略を行いません。
3. `HumiditySolverContext` は湿度の未知節点と行列の構造を照合します。係数も一致すれば数値分解を、右辺も一致し必要精度を満たせば解を再利用します。`solveSensitivity` は右辺が厳密にゼロの列だけを除いて解き、元の列順に戻してから残差を確認し、呼出し元でコイル応答を加えます。
4. `checkFull` で壁温を復元し、元の行と移流等の補正を合わせて検査します。枝流量と密度比は候補の評価値を検査・確定の両方で参照します。並列枝と逆流を区別するため、組立・検査・確定でグラフの走査順をそろえます。
5. PTX で求めた吹出湿度が通常の水分求解では固定境界となる場合、未知節点が変わるので行列を組み直します。連成・非連成とも各試行で時刻開始時の含水率を復元します。非連成では未知節点の絶対湿度だけを時刻開始値に戻し、空調の吹出境界を保持します。

### 5.1 何が収束判定に入るか

```mermaid
flowchart LR
    subgraph ALWAYS["常に（有効フラグ時）"]
        P["圧力変化"]
        T["温度変化"]
    end
    subgraph OPT["条件付き"]
        X["湿度変化<br/>moisture_enabled"]
        Q["潜熱変化<br/>latent フィードバック有効時"]
    end
    ALWAYS --> DEC["evaluateInnerCoupling"]
    OPT --> DEC
```

判定・上限・温度緩和・物理範囲の規範は [仕様 §4](../../docs/specification/06_coupling.md#4-収束判定)、先行増風量は [仕様 §5](../../docs/specification/06_coupling.md#5-外側の再計算) です。

| 仕様の項目 | 実装 |
|---|---|
| 収束判定（式 6-1、6-2） | `evaluateInnerCoupling`（`simulation_coupling_control.cpp`） |
| 次の反復で見込まれる変化（§4.0） | `CouplingChangePredictor`（`simulation_runner_helpers.h`） |
| 温度緩和（§4.1） | `couplingTemperatureRelaxation`、`relaxTemperatureByVertex`。定数 `kCouplingTemperatureStallRelaxation`・`kCouplingTemperatureMaxMixedStepK`（`simulation_runner_helpers.h`） |
| 物理範囲（§4.2） | `couplingTemperatureUnphysical`・`couplingHumidityUnphysical`（`kCouplingTemperatureAbs*`・`kCouplingHumidityAbs*`） |
| 先行増風量 | `simulation_inner_coupling.cpp` の内側反復 |

圧力は換気網の出力と同じ節点順で前反復値を保存し、現在の節点圧力を直接参照して最大差を求めます。診断に使う節点名も同じ順序です。

温度は固定境界を含む全節点で緩和前の差を求め、緩和した節点だけを書き戻しながら差の最大値を更新します。異常温度の検査対象は温度を解く節点です。逐次求解で圧力計算に使う温度を同期した後、緩和または棄却で温度を変更した場合は、換気網に存在する計算節点だけを再同期します。熱と換気で節点番号が同じとは仮定しません。

### 5.2 湿度・潜熱の分岐（概念）

```mermaid
flowchart TD
    A["calc_flag.x && moisture_enabled"] -->|Yes| B["内側で毎反復 x 更新"]
    A -->|No かつ x ON| C["外側で decoupled 1 回"]
    A -->|x OFF| D["湿度計算なし"]
    B --> E["潜熱フィードバック可"]
    C --> F["潜熱フィードバック無効（ゼロ）"]
```

条件と状態の扱いの規範は [仕様 §3](../../docs/specification/06_coupling.md#3-湿気潜熱の有効条件) です。非連成の各更新前に未知湿度ノードの x と w を開始値へ戻すのは `restoreUnknownHumidityStateToGraph`・`restoreWPrevToGraph`、内側の積分基準は `initial.humidityX`・`initial.moistureW` です。非連成時は潜熱を更新しません。

潜熱連成時は湿気評価用の配列に相変化熱を求め、全節点に共通の緩和係数を決めます。緩和後の値を書き戻す際に、更新前からの最大変化量（緩和前・後の両方）、許容値の基準となる最大絶対値、緩和前後の差を集計します。乾燥解の再利用には適用した潜熱の完全一致が必要です。時刻末の受理検査では水分収支と相変化熱を改めて計算します。受理検査用の水分収支は作業領域に残し、再試行がなく時刻の出力計算が成功してから、直近の求解結果と配列を交換します。

条件の実装は [`simulation_inner_coupling.h`](../solver/simulation_inner_coupling.h)、更新順序は [`simulation_inner_coupling.cpp`](../solver/simulation_inner_coupling.cpp)、入力制約は [`sim_constants_parser.cpp`](../solver/parser/sim_constants_parser.cpp) を参照してください。
湿気回路網の詳細は [`moisture_network_phase1.md`](moisture_network_phase1.md)。

---

## 6. 空調評価の 3 段階

`runAirconIteration()` は早期 return します（後段を飛ばす）。  
処理熱（能力制限）を先に確定し、DUCT 風量補正は最後に行う（同時更新による振動を避ける）。最低能力付近のON/OFFホールドは `min_process` の1.2倍で入る。DUCTの必要負荷は上書きせず、風量は `max(必要負荷, min_process)` に比例する連続な下限付きの則で決める。ファンPQの外側更新は速度比を旧値と目標の中点へ、2 回目からは割線法で進め（残差が減らなければ中点）、更新前の目標差で収束判定する。
能力制限中・設定未達の風量比は `Q_max`、設定維持中は `|required_heat_w|`（無いときは `Q_max`）。未達は 0.5 K を超えて入ったら設定到達まで `Q_max` を維持する。計測コイル熱は使わない（`V∝Q_meas∝V` の 0 縮小を防ぐ）。内側連成では温度に加え、未知湿度ノードの絶対湿度も物理範囲を検査し、範囲外の候補を成功として採用しない。

```mermaid
flowchart TD
    A["1. controlAllAircons"] --> B{"ON/OFF 変化?"}
    B -->|Yes| R2["RecomputeForControl"]
    B -->|No| E["2. checkAndAdjustCapacity"]
    E --> F{"設定温度 or 吹出湿度?"}
    F -->|能力| R3["RecomputeForCapacity"]
    F -->|湿度のみ / なし| C["3. checkAndAdjustDuctCentralAirflow"]
    C --> D{"風量変更?"}
    D -->|Yes| R1["RecomputeForFlow"]
    D -->|No| G{"吹出湿度のみ?"}
    G -->|Yes| R4["RecomputeForSupplyHumidity"]
    G -->|No| OK["Accept"]
```

各段階は `AirconStateProposal` を積み上げ、理由を OR 集約します。

設定温度の二系統:

```mermaid
flowchart LR
    REQ["requestedSetpoint<br/>current_requested_pre_temp<br/>スケジュール"] --> ON["ON/OFF<br/>OFF中は温度 / ON中はQreq"]
    EFF["effectiveSetpoint<br/>current_pre_temp<br/>能力制限で可動"] --> FIX["熱ソルバ fixed-row"]
    FIX --> QR["required_heat_w<br/>符号付き処理熱量"]
    QR --> ON
```

ON 中かつ `set_node` が実効設定近傍にあるときだけ `required_heat_w` を使います。  
室温が大きく外れている解では温度バンドへフォールバックし、ON/OFF 振動を防ぎます。能力探索が最終検証後も上限を満たせない場合は Accept せず例外終了します。

`required_heat_w` は通常、set 熱収支から空調寄与を除いて求めます。  
`set ≠ in/out`（遠隔 set）では dual-row 後に set 収支が ≈0 となるため、コイル処理熱量へフォールバックします。

---

## 7. 熱源の分離（外側・内側で共有）

外側ループは熱源を役割別に持ちます。

```mermaid
flowchart TB
    SCH["scheduled<br/>入力 heat_source"] --> SUM["compose → ノード heat_source"]
    LAT["humidityLatent<br/>潜熱。ステップ間持ち越し可"] --> SUM
    SUM --> THERM["熱方程式 RHS"]
```

規範は [仕様 §4.3](../../docs/specification/06_coupling.md#43-熱源の分離) です。正本の型は `SeparatedHeatSources`、合成は `composeHeatSourcesIntoGraph` です。各外側反復の内側連成開始時に合成し、その後は潜熱更新時に再合成します。空調制御直前にノード `heat_source` をゼロ化する処理は行いません。
---

## 8. コード対応表

| 図の箱 | 主なファイル |
|---|---|
| タイムステップ全体 | `simulation_runner.cpp` |
| 内側連成 | `simulation_inner_coupling.cpp` |
| 圧力・温度・湿度の同時求解 | `core/coupled_solver.cpp`、`core/coupled_solver_policy.cpp` |
| 圧力+熱 1 回 | `simulation_coupled_step.cpp` |
| 圧力の試行順 | [`pressure_solve_pipeline.md`](pressure_solve_pipeline.md) |
| 収束判定 | `simulation_coupling_control.cpp` |
| 空調 3 段階 | `simulation_aircon_iteration.cpp` |
| ON/OFF・能力・風量 | `aircon/aircon_controller.cpp` ほか |
| メトリクス | `simulation_metrics.h` |

---

## 9. 関連ドキュメント

- [`pressure_solve_pipeline.md`](pressure_solve_pipeline.md) — 換気圧力の試行順
- [`simulation_overview.md`](simulation_overview.md) — 計算順の文章版
- [`aircon_control.md`](aircon_control.md) — 空調制御・メトリクス
- [`moisture_network_phase1.md`](moisture_network_phase1.md) — 湿気・潜熱
- [建築環境工学の基礎](../../docs/building_environment_engineering_basics.md) — 物理の全体像

仕様と既存テストの対応、および未確認の検証範囲は [仕様・実装・テスト対応表](specification_traceability.md) を参照してください。

## 収束診断

温度・湿度・潜熱の連成判定は、緩和前の候補と前反復状態との差も要求する。小さい緩和係数によって更新量だけが小さくなっても成功にしない。失敗入力の保存と再実行は [収束診断手順](convergence_diagnostics.md) を参照。

## 採用状態の共通成功判定

`AirconIterationAction::Accept` は制御状態が安定したことを表す。出力前に `simulation_acceptance.cpp` の `evaluateAcceptedState` が、[仕様 表 6-1](../../docs/specification/06_coupling.md#51-採用状態の受理検査) の検査を行う。湿気の未知数・固定境界の役割は `humiditySolveNode` で統一している（[moisture_network_phase1.md](moisture_network_phase1.md) §2）。

`log.verbosity > 0` では受理した各時刻に `[受入検査] 最終状態整合` と、熱・湿度・潜熱の残差を記録する（熱は `thermal_max_W` と温度欠損 `thermal_defect_K`）。熱の受理は `ThermalSolverLinearDirect::validateCurrentState` が `couplingTemperatureTol` で判定し、`[熱] 熱計算(採用状態)` に合否を記録する。不合格は `[受入検査] 熱の受理検査不合格`。回帰試験は `engine/tests_py/test_convergence_acceptance.py` が水分保存、遠隔制御の能力上限、暖冷房×ファン/固定流量の負荷急変、潜熱の偽収束を検証する。

吹出の飽和上限は共通成功判定の対象である。温度優先の `pre_rh` は室RH未達の評価だけに使い、冷却に伴う除湿量は `latent_method` で求める。湿度優先・温湿度満足の室RH制御は別途水分収支から要求を求める。これらの制約を満たしても、実機のコイル特性や適用範囲を保証するものではない。


### 制御候補と吹出湿度の反復上限

規範は [仕様 §5](../../docs/specification/06_coupling.md#5-外側の再計算) です。吹出湿度の境界が上限内で安定しなければ `humidity_not_converged` で停止します。メトリクスの `outer_iterations` は全ての物理再求解を数えるため、制御探索の上限を超えることがあります。

行き止まり枝の縮約は [仕様 第七章 §6.6](../../docs/specification/07_ventilation.md#66-行き止まり流路の縮約)、孤立ノードの扱いは [仕様 §5.2](../../docs/specification/06_coupling.md#52-孤立ノード) です。

## 空調の再計算と時刻開始状態への復元（#422）

同一時刻でも、連成反復を続ける場合と、時刻の開始状態から解き直す場合がある。下表の順に内側から処理する。

|判定|継続・復元の範囲|上限・異常終了|
|---|---|---|
|発停・能力・風量・吹出湿度|この優先順で再計算理由を選ぶ。吹出湿度だけは境界反復として数える|湿度境界の上限に達したら HumidityNotConverged。通常の制御へ戻ると境界回数をリセット|
|風量候補の棄却・次候補|棄却時に直近の受理候補の熱源を復元。候補切替で制御・境界回数をリセットし、時刻内の通算値は維持|切替上限は空調機台数の8倍。内部求解の失敗から次に進めないときは元の例外を再送出|
|受理検査・凝縮補正|受理検査の失敗、次の風量候補、凝縮補正の順に継続を判定する。すべて通過したときだけ受理|制御回数の上限に従う。仮停止の早期終了では制御回数だけ加算|
|仮停止棄却・湿り空気の緩和再試行|時刻開始へ復元し、解法選択も試行前に戻す。後者は単一ダクト冷房で所定の連成反復上限に達した場合に限定|同じ設定幅でいずれか1回。再失敗は外側に渡す|
|逆モード吹出|時刻開始へ復元し対象機だけOFFにする。成否にかかわらず予定モードを戻す|同じ時刻で1回。再失敗時は棄却を記録し終了|
|通常暖房の再起動幅|幅の明示指定がなく AirconMaxIterations の場合に、時刻開始へ復元し次の既存幅を試す|逆モード再試行後や最終幅では打ち切る。次時刻は初期幅から開始|

湿度制御で風量候補を棄却すると、熱・換気回路と [AirconTrialState](../solver/aircon/aircon_timestep_state.h) を候補保存時点に戻します。風量探索の試行済み・未試行リストは候補間で引き継ぎ、対象機の風量比を戻してから次の候補を選びます。前時刻の風量を初期値にした試行が失敗した場合は、風量探索をクリアして標準の初期条件からやり直します。

時刻開始への復元対象は回路状態、風圧履歴、圧力収束フラグ、空調の継続状態。復元後は圧力の求解情報と湿度キャッシュを無効化し、熱回路の構造変更を通知して換気風量を再同期する。受理後の伝導履歴更新を重複させない。

### 連成反復の診断

`simulation_coupling_observer.h` は求解前の入力と求解後の圧力・流量を記録する。外側の再試行をまたぐ集計は時刻ごとに保持し、内側の反復開始時は流量差の比較をリセットする。`VTSIMNX_COUPLING_PROFILE=1` で集計、`VTSIMNX_COUPLING_TRACE=1` で集計と明細を出力する。これらの観測値は収束判定には使わない。
