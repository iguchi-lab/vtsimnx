# 換気圧力求解の試行地図

> **実装説明** — 流量式・合否の規範は [仕様 第七章](../../docs/specification/07_ventilation.md)。連成の入れ子は [計算ループ](simulation_loops.md)。この文書は「どの不合格で次の段へ進むか」の現状地図です。関数名は公開 API ではありません。

対象実装: 現状の `main`（司令塔・Ceres 試行・fallback・mixed opening・流量評価がファイルと型で分かれた状態）。食い違う場合はコードを優先します。

合否は Ceres の終了理由ではなく、`calc_p` ノードの体積流量収支 `max|r_i| ≤ ventilationTolerance` です。固定圧境界の収支は判定に入れません。

---

## 1. 呼び出しの二層

連成ステップはソルバ本体を直接呼ばず、風圧継続で包みます。行き止まり除去は求解の外側です。

```mermaid
flowchart TD
    STEP["performCoupledStepCalculation"] --> ID["風圧ノード識別<br/>行き止まり除去前"]
    ID --> RED["PassiveDeadEndReduction<br/>葉の未知圧を一時除去"]
    RED --> WIND["solvePressureWithWindContinuation"]
    WIND --> SOLVE["network.solvePressureDetailed<br/>= PressureSolver::solveDetailed"]
    SOLVE --> EXP["reduction.expand<br/>葉の圧・流量0を復元"]
    EXP --> ACC{"accepted?"}
    ACC -->|Yes| APPLY["applySolveResults → 熱へ"]
    ACC -->|No| ERR["PressureNotConverged"]
```

| 層 | 入口 | 不合格のとき |
|---|---|---|
| 連成 | `simulation_coupled_step.cpp` | 不採用解はグラフへ載せない。熱計算へ進まない |
| 風圧継続 | `wind_pressure_continuation.cpp` | 通常求解のあとに補間または初期値再試行。失敗時は呼び出し前の圧へ戻す |
| 圧力ソルバ | `PressureSolver::solveDetailed` | 通常試行 → スーパーノード fallback → `mixed_opening` |
| 行き止まり | `passive_dead_end_reduction.h` | 求解前後の縮約・復元。許容値は変えない |

---

## 2. PressureSolver 内部

`PressureSolver::Impl::solvePressures()`（`pressure_solver_orchestrate.cpp`）の段です。各段の途中で物理合格ならそこで返します。

```mermaid
flowchart TD
    A["未知圧ノード?"} -->|なし| F["fixed_pressure<br/>流量だけ評価"]
    A -->|あり| B["通常試行 PressureCeresTrials"]
    B --> P{"物理合格?"}
    P -->|Yes| OK1["method=primary"]
    P -->|No| C["スーパーノード fallback"]
    C --> W{"warm-start 合格?"}
    W -->|Yes| OK2["method=fallback_warmstart"]
    W -->|No| D["開口がある?"}
    D -->|No| NG["不採用<br/>method 空"]
    D -->|Yes| M["mixed_opening"]
    M --> Q{"物理合格?"}
    Q -->|Yes| OK3["method=mixed_opening"]
    Q -->|No| NG
    F --> R{"流量評価 OK?"}
    R -->|Yes| OK0["method=fixed_pressure"]
    R -->|No| NG
```

`refineForCoupling=true`（内側連成で圧力変化だけが残ったとき）は、通常試行の①標準 LM を飛ばし、勾配精密化から始めます。物理許容値は変えません。

---

## 3. 通常試行（同一の Ceres 問題）

未知変数はノード圧力だけです。枝流量は残差の中で評価します。問題構成は `pressure_constraints.cpp`、試行設定は `pressure_solver_trial_spec.h`。

途中で物理合格なら残りを打ち切ります。Ceres が `CONVERGENCE` でも不合格なら次へ進みます。

| 順 | ログ上の呼び方 | 方式 | 次へ進む条件 |
|---|---|---|---|
| ① | 標準設定 | LM + DENSE_QR。未知圧 64 以上なら疎 CHOLESKY があれば切替 | 物理未達、または `refineForCoupling` でスキップ |
| 勾配精密化 | 勾配停止 1e-16、残差正規化 | 同上 | 物理未達 |
| ② | 堅牢 | DOGLEG + DENSE_QR、停止許容 10 倍 | 物理未達 |
| ③ | DENSE_SCHUR | DOGLEG | 物理未達 |
| ④ | SPARSE_NORMAL_CHOLESKY | DOGLEG、停止許容 100 倍 | 物理未達 |
| ⑤ | 段階的緩和 | 二段階 DOGLEG | 物理未達 |
| ⑥ | Line Search | L-BFGS + Wolfe | 物理未達 |
| ⑦ | 超精密 | DOGLEG、相対停止を残差スケールで緩和 | 物理未達 → fallback |

集約ソルバと全節点再解も ①〜⑦（と勾配精密化）を同じ順で持ちます。通常試行と全節点再解は物理合格で打ち切り、集約は Ceres CONVERGENCE で打ち切ります。

---

## 4. スーパーノード fallback

通常試行が尽きたあとに入ります。入口は `PressureFallbackSolver::run`。

| 条件 | 動作 |
|---|---|
| 集約後の代表点 < 2 | 省略して `nullopt`（次は `mixed_opening`） |
| 外部反復 | 最大 5、最低 2。各周でエッジ特性を復元してから 集約 → 界面固定流量 → 全節点再解 |
| 集約ソルバ未収束、または界面流量が作れない | 外部反復を打ち切り、最後の種圧で通常ソルバを warm-start |
| 復元後に質量収支と界面流量が両方合格 | `finalHaveSolution`。warm-start へ |
| 復元後コスト改善が 0.5% 未満（2 周目以降） | 打ち切り、warm-start |
| warm-start の通常試行が物理合格 | `method=fallback_warmstart` で採用 |
| warm-start も不合格 | `nullopt` → `mixed_opening` |

グラフ改変は `EdgeMutationGuard` が巻き戻します。採用判定は必ず元の枝特性へ戻したあとの流量式です。

---

## 5. mixed_opening（PR #86）

fallback が採用できなかったあとに一度だけ走ります。

| 項目 | 内容 |
|---|---|
| 対象枝 | `simple_opening`、係数が正、少なくとも一端が未知圧、自己ループでない |
| 対象が 0 本 | スキップ（不採用のまま） |
| 未知数 | 未知圧に加え、対象開口の体積流量 |
| 拘束 | 混合流量収支 + 開口の圧力—流量関係 + ゲージ |
| 採用時の流量 | 補助未知数は捨て、元の流量式で全枝を再評価 |
| 合格 | `method=mixed_opening`、`usedFallback=true` |
| 不合格 | 不採用。ここではこれ以上試さない |

---

## 6. 風圧継続（ソルバの外側）

`runWindPressureContinuation` は、上記 2〜5 をまとめた `solve()` を先に 1 回呼びます。

| 最初の `solve()` | 次 |
|---|---|
| 合格 | 目標風圧を履歴へ commit。継続しない |
| 不合格、かつ履歴あり・目標風圧が受理値から変化 | N=8, 32, 128 で全対象を同時補間。中間解は初期値のみ。各分割でまた `solve()`（通常+fallback+mixed） |
| 不合格、目標風圧が受理値と同じ | 固定風圧のまま未知圧初期値を変えて再試行（不採用解、中間、元の初期値。最後は精密化フラグを反転） |
| 不合格、対象なし・履歴なし | 最初の不採用解を返す |
| 継続の全試行が失敗 | 固定圧と未知圧を呼び出し前へ戻し、最初の不採用解を返す |

空の `simulation.wind_pressure_nodes` は継続を無効にします。未指定なら行き止まり除去前の `calc_p=false` 全ノードです。

---

## 7. ファイル対応

| 役割 | ファイル |
|---|---|
| 連成からの入口 | `simulation_coupled_step.cpp` |
| 風圧継続 | `core/ventilation/wind_pressure_continuation.{h,cpp}` |
| 行き止まり | `core/ventilation/passive_dead_end_reduction.h` |
| 公開 API | `core/ventilation/pressure_solver.h` |
| 司令塔 | `pressure_solver_orchestrate.cpp`（`Impl::solvePressures`） |
| セットアップ | `pressure_solver.cpp`、型は `PressureSolverSetup`（`pressure_solver_internal.h`） |
| 流量評価・合否 | `PressureFlowEval`（`pressure_flow_eval.{h,cpp}`） |
| 通常 Ceres 試行 | `PressureCeresTrials`（`pressure_ceres_trials.h`, `pressure_solver_ceres.cpp`, `pressure_solver_trial_spec.h`） |
| 集約（スーパーノード代表圧） | `pressure_solver_fallback_aggregate.cpp` |
| 全節点再解（界面流量固定後） | `pressure_solver_fallback_full.cpp` |
| 開口流量を未知にした再試行 | `PressureMixedOpeningSolver`（`pressure_mixed_opening.h`, `pressure_solver_mixed_opening.cpp`） |
| fallback 後の通常再試行 | `pressure_solver_warmstart.cpp`（`PressureFallbackSolver`） |
| 残差・開口拘束・ゲージ | `pressure_constraints.{h,cpp}` |
| 流量式 | `flow_curve.h`, `flow_calculation.h`, `flow_jacobian.h` |
| 物理合否 | `pressure_balance.h` |
| fallback 入口 | `PressureFallbackSolver`（`pressure_fallback_solver.h`, `pressure_solver_fallback.cpp`） |
| 分割・界面固定・合否 | `pressure_solver_fallback_{partition,mutation,decision}.cpp` |
| 戻り値 | `pressure_solve_result.h` |

関連テスト: `test_pressure_constraints.cpp`（開口再試行）、`test_wind_pressure_continuation.cpp`、`test_pressure_solver_safety.cpp`、`test_pressure_acceptance_coupling.cpp`、`test_pressure_sparse_blocks.cpp`、`test_flow_math.cpp`。

---

## 8. 整理するときの境界

この地図は処理順の説明です。次を同じ変更に混ぜないでください。

- 流量式・許容値・合否条件（仕様第七章）
- Ceres 残差の式そのもの
- 試行列の並べ替えや合否判定の変更
