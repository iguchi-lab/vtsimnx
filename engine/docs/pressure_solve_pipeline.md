# 換気圧力求解の試行地図

> **実装説明** — 流量式・合否の規範は [仕様 第七章](../../docs/specification/07_ventilation.md)。連成の入れ子は [計算ループ](simulation_loops.md)。この文書は「どの不合格で次の段へ進むか」の現状地図です。関数名は公開 API ではありません。

対象実装: 現状の `main`（司令塔・Ceres 試行・fallback・mixed opening・流量評価がファイルと型で分かれた状態）。食い違う場合はコードを優先します。

合否・試行の設定値・代替解法の閾値は [仕様 第七章 §6](../../docs/specification/07_ventilation.md#6-数値解法合否) が正本です。この文書はそれらを関数・ファイル・ログに対応付けます。値を変えるときは仕様とコードを直し、ここには写しません。

---

## 年間比較で Ceres 不使用を検査する

[東京年間比較の実行手順](../../docs/records/aircon_control_2026-12-20.md) の `scripts.paired_tokyo` は、各条件の JSON と `PAIRED` 行の `pressure` に呼出し・理由別件数を保存する。計測項目がない旧版は `null` で、成功ステップ数が0でも不使用とは判定しない。

`--require-no-ceres` を付けると比較先の全実行（反復・計測用を含む）で実呼出し0回を要求し、未計測も不合格にする。基準版には要求しない。時系列の完全一致も求めるときは `--require-identical` を併用する。どちらも解法や許容値には影響しない。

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
    A -->|あり| N["自前 Newton（pressure_newton.cpp）"]
    N --> NP{"物理合格?"}
    NP -->|Yes| OK1
    NP -->|No| B["通常試行 PressureCeresTrials"]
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

## 3. 自前 Newton（#235）

`ventilation::solvePressureNewton()`（`pressure_newton.cpp`）が、Ceres の `Problem` に登録した残差ブロックの `CostFunction::Evaluate` を直接呼んで、疎ヤコビアンを組み、Gauss–Newton（`Eigen::SparseQR`、Armijo の後退直線探索）で解きます。残差の最大値が 0.1·ε_v 以下になったら `checkSearchStop()` で物理合否を判定し、合格ならそこで返します（`method=primary`、ログ `Newton: 収束`）。未収束・特異・直線探索失敗・物理不合格のときは出発点に戻し、次の Ceres 試行に進みます（ログ `→ Ceres`）。損失関数や多次元パラメータブロックがある問題は扱わず、そのまま Ceres に進みます。`refineForCoupling` のときは使いません。

計測値: `pressure_newton_accepted`（Newton で受理）、`pressure_newton_to_ceres`（Newton を試して Ceres に回った）、`pressure_newton_iterations`。

`pressure_ceres_calls` は圧力求解で実際に呼んだ `ceres::Solve` の回数。再試行・代替解法・成功ステップ0の呼出しも含む。
次の3項目は Ceres を1回以上使った**圧力求解の件数**を、開始理由で重複なく分ける。風圧継続の各求解も数える。

- `pressure_ceres_refinement` 連成の精密化要求
- `pressure_ceres_after_newton` 通常求解で Newton を試行後に Ceres を使用
- `pressure_ceres_other` 通常求解で Newton が利用できない場合など

1件で複数回呼ぶ場合があるため、3項目の合計は呼出し回数以下となる。全圧固定で流量だけを評価した場合はどれにも加算しない。


---

## 4. 通常試行（同一の Ceres 問題）

未知変数はノード圧力だけです。枝流量は残差の中で評価します。問題構成は `pressure_constraints.cpp`、試行設定は `pressure_solver_trial_spec.h`。

途中で物理合格なら残りを打ち切ります。Ceres が `CONVERGENCE` でも不合格なら次へ進みます。

| 順 | ログ上の呼び方 | 設定関数（`pressure_solver_trial_spec.h` / `pressure_solver_ceres.cpp`） |
|---|---|---|
| ① | `①標準設定` | `configureStandardLmQr` + `selectPressureLinearSolver`。`refineForCoupling` ではスキップ |
| 勾配精密化 | `勾配停止を精密化` | `configureGradientRefinement`、`normalizeFlowResiduals=true` |
| ② | `②堅牢設定` | `configureRobustDoglegQr` |
| ③ | `③DENSE_SCHUR設定` | `configureDoglegDenseSchur` |
| ④ | `④SPARSE_NORMAL_CHOLESKY設定` | `configureDoglegSparseCholesky` |
| ⑤ | `⑤段階的緩和法(段階1/2)` | `PressureCeresTrials::runTwoStageRelaxation` |
| ⑥ | `⑥Line Search方式` | `configureLineSearchLbfgs` |
| ⑦ | `⑦超精密設定` | `PressureCeresTrials::runUltraPreciseTrial` |

各段の設定値は[仕様 表 7-1](../../docs/specification/07_ventilation.md#63-通常解法の試行)です。①〜④の並びは `primaryTrustRegionTrials()` にあり、⑤〜⑦は `searchPrimaryPressure()` が続けて呼びます。

集約ソルバと全節点再解も ①〜⑦（と勾配精密化）を同じ順で持ちます。通常試行と全節点再解は物理合格で打ち切り、集約は Ceres CONVERGENCE で打ち切ります。

---

## 5. スーパーノード fallback

通常試行が尽きたあとに入ります。入口は `PressureFallbackSolver::run`。

手順と閾値は[仕様 §6.4](../../docs/specification/07_ventilation.md#64-代替解法スーパーノード)です。

| 仕様の手順 | 関数・ファイル | 不成立のとき |
|---|---|---|
| 1〜3 候補枝・強弱分離・集約 | `detectSupernodePartition`（`pressure_solver_fallback_partition.cpp`）、`hasClearConductanceSeparation`（`pressure_balance.h`） | `condensedNodeCount < 2` で `nullopt`（次は `mixed_opening`） |
| 4(a) 代表圧の回路網 | `solveAggregatedNetwork`（`pressure_solver_fallback_aggregate.cpp`） | 外部反復を打ち切り warm-start |
| 4(b) 界面の固定流量化 | `freezeInterfaceFlows`（`pressure_solver_fallback_mutation.cpp`） | 同上 |
| 4(c) 全節点再解 | `solveFullNetwork`（`pressure_solver_fallback_full.cpp`） | — |
| 5 候補判定・打ち切り | `evaluateFallbackOuter`（`pressure_solver_fallback_decision.cpp`）、`decideFallbackOuterProgress`・`acceptInterfaceFlowConsistency`（`pressure_balance.h`） | 合格で `finalHaveSolution`、改善不足で打ち切り |
| warm-start | `tryPrimaryWarmStart`（`pressure_solver_warmstart.cpp`） | 合格で `method=fallback_warmstart`、不合格で `nullopt` → `mixed_opening` |

グラフ改変は `EdgeMutationGuard` が巻き戻します。採用判定は必ず元の枝特性へ戻したあとの流量式です。

---

## 6. mixed_opening（PR #86）

fallback が採用できなかったあとに一度だけ走ります。条件は[仕様 §6.5](../../docs/specification/07_ventilation.md#65-開口流量を未知数にした再試行)です。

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

## 7. 風圧継続（ソルバの外側）

`runWindPressureContinuation` は、上記 2〜6 をまとめた `solve()` を先に 1 回呼びます。補間の分割数・再試行の初期値は[仕様 §6.7](../../docs/specification/07_ventilation.md#67-風圧継続)です。

| 最初の `solve()` | 次 |
|---|---|
| 合格 | 目標風圧を履歴へ commit。継続しない |
| 不合格、かつ履歴あり・目標風圧が受理値から変化 | 分割補間。各分割でまた `solve()`（通常+fallback+mixed） |
| 不合格、目標風圧が受理値と同じ | 固定風圧のまま未知圧初期値を変えて再試行 |
| 不合格、対象なし・履歴なし | 最初の不採用解を返す |
| 継続の全試行が失敗 | 固定圧と未知圧を呼び出し前へ戻し、最初の不採用解を返す |

空の `simulation.wind_pressure_nodes` は継続を無効にします。未指定なら行き止まり除去前の `calc_p=false` 全ノードです。

---

## 8. ファイル対応

| 役割 | ファイル |
|---|---|
| 連成からの入口 | `simulation_coupled_step.cpp` |
| 風圧継続 | `core/ventilation/wind_pressure_continuation.{h,cpp}` |
| 行き止まり | `core/ventilation/passive_dead_end_reduction.h` |
| 公開 API | `core/ventilation/pressure_solver.h` |
| 司令塔 | `pressure_solver_orchestrate.cpp`（`Impl::solvePressures`） |
| セットアップ | `pressure_solver.cpp`、型は `PressureSolverSetup`（`pressure_solver_internal.h`） |
| 流量評価・合否 | `PressureFlowEval`（`pressure_flow_eval.{h,cpp}`） |
| 自前 Newton | `pressure_newton.{h,cpp}`（`solvePressureNewton`） |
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

## 9. 整理するときの境界

この地図は処理順の説明です。次を同じ変更に混ぜないでください。

- 流量式・許容値・合否条件（仕様第七章）
- Ceres 残差の式そのもの
- 試行列の並べ替えや合否判定の変更

### 圧力を調整できない回路（#460）

全節点の圧力が既知なら従来通り流量のみを評価する。`calc_p` 節点があっても、固定風量や停止中の枝だけで主問題のパラメータ数が0なら、現在圧力で流量と収支を毎回評価する。この場合、圧力を変えて収支を改善できないので Newton・Ceres・代替解法に進まない。通常時・精密化時とも物理収支を満たさない結果は棄却する。
