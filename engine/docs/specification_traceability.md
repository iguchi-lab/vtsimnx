# 仕様・実装・テスト対応表

この文書は、変更時に読む仕様、実装、既存テストを結び付けるための索引です。対象は入力時系列、連成制御、湿度・潜熱、空調の運転制御です。全機能の検証完了を示す一覧ではありません。

## 文書の読み分け

公開文書の層は [docs/README.md](../../docs/README.md) です。使い方（`docs/`）、実装契約（このディレクトリ）、規範仕様（`docs/specification/`）を混ぜないでください。

- **契約・計算仕様**: 入出力、単位、条件、期待する動作。変更する場合は互換性と計算結果への影響を評価します。
- **実装説明**: 関数構成、処理順、キャッシュなど、現在のコードを理解するための説明。関数名そのものは公開 API の保証ではありません。
- **現行の制約・近似**: 対象外の条件、近似、安定化によって失われる性質。意図した物理モデルと区別します。
- **将来案**: 未実装の提案。現在の対応機能や保証として扱いません。

文書とコードが食い違う場合、コードの挙動は「現状の観測結果」として記録し、文書またはコードを自動的に正しいと決めないでください。計算の根拠、公開契約、既存テストを確認し、意図した仕様を決めて修正します。

## 変更時の対応表

パスは各リンクから参照できます。テスト名は検索用です。「検証範囲」は既存テストを読んで確認した観点であり、この文書の更新時にテストを実行したという意味ではありません。

| 対象・期待する動作 | 仕様 | 実装 | 既存テスト・検証範囲 |
|---|---|---|---|
| 時系列の長さ 1 を展開し、不一致を拒否する | [builder入力 §5](builder_json.md) | [validate.py](../app/builder/validate.py): `_normalize_node_series_fields` ほか | [test_validate.py](../tests_py/builder/test_validate.py): `test_node_timeseries_broadcasts_length_one`, `test_node_timeseries_rejects_mismatched_length`, `test_vol_timeseries_rejects_mismatched_length` |
| 内側連成の不要判定・最小反復・未収束終了 | [計算ループ §5.1](simulation_loops.md) | [simulation_coupling_control.cpp](../solver/simulation_coupling_control.cpp): `evaluateInnerCoupling` | [test_simulation_control_flow.cpp](../solver/tests_cpp/test_simulation_control_flow.cpp): `testInnerCouplingBreakNoNeed`, `testInnerCouplingConvergedOnSecond`, `testInnerCouplingMaxIterations`, `testInnerCouplingPressureFirstFail`。判定関数の分岐を検証 |
| 非物理な熱解・湿気解は混合せず棄却し、矛盾する処理熱量では設定探索しない | [計算ループ §5.1](simulation_loops.md)、[空調制御 §6](aircon_control.md#6-能力制限) | [simulation_inner_coupling.cpp](../solver/simulation_inner_coupling.cpp)、[aircon_capacity.cpp](../solver/aircon/aircon_capacity.cpp)、[能力制御](../solver/aircon/aircon_controller_capacity.cpp)・[湿度探索](../solver/aircon/aircon_controller_humidity_search.cpp): `applySupplyHumidityBoundary`、`advanceHumidityOvercoolSearch`、`capacitySearchTarget`、`advanceCapacityLimitSearch`、`recoverHumiditySpareCapacity`。[aircon_tolerances.h](../solver/aircon/aircon_tolerances.h) と `aircon_airflow.h` の許容差は単位付き。値は直書き 1e-N と同じ | [test_simulation_control_flow.cpp](../solver/tests_cpp/test_simulation_control_flow.cpp): `testUnphysicalTemperatureDetection`, `testUnphysicalHumidityDetection`。[test_aircon_capacity.cpp](../solver/tests_cpp/test_aircon_capacity.cpp): 処理熱量 61198 W でも設定 20 °C を下げない |
| 未知数ノードの x・w・c は初期値。一定の配列は畳み、変化する配列は拒否する | [仕様 第五章](../../docs/specification/05_solver_json.md) | [validate.py](../app/builder/validate.py): `_collapse_state_initial_value`、[nodes_parser.cpp](../solver/parser/nodes_parser.cpp): `keepStateAsInitialValue` | [test_validate.py](../tests_py/builder/test_validate.py): `test_unknown_state_constant_series_collapses_to_initial_value`, `test_unknown_state_varying_series_is_rejected`。[test_parser_nodes_required.cpp](../solver/tests_cpp/test_parser_nodes_required.cpp)。[test_state_initial_series.py](../tests_py/physics/test_state_initial_series.py) |
| 採用状態の熱収支は対角係数で正規化した温度欠損を連成の温度許容で判定する | [仕様 表 6-1](../../docs/specification/06_coupling.md#51-採用状態の受理検査)、[計算ループ](simulation_loops.md#採用状態の共通成功判定) | [thermal_solver_linear_direct.cpp](../solver/core/thermal/thermal_solver_linear_direct.cpp): `validateCurrentState`、[thermal_direct_postprocess.cpp](../solver/core/thermal/thermal_direct_postprocess.cpp): `maxNormalizedTemperatureDefectK`、[simulation_acceptance.cpp](../solver/simulation_acceptance.cpp): `evaluateAcceptedState` | [test_thermal_acceptance_defect.cpp](../solver/tests_cpp/test_thermal_acceptance_defect.cpp)。[test_convergence_acceptance.py](../tests_py/test_convergence_acceptance.py): `test_phase_change_heat_is_balanced_before_acceptance` |
| 1 時間ステップの空調探索状態は reset / capture / restore を同じ型で行う | [空調制御 §4.4](aircon_control.md#44-温度バンドと再起動) | [aircon_timestep_state.h](../solver/aircon/aircon_timestep_state.h)、[graph_types.h](../solver/types/graph_types.h): `AirconTimestepNodeState`、[simulation_runner.cpp](../solver/simulation_runner.cpp): `TimestepAttemptStart` | [test_aircon_controller.cpp](../solver/tests_cpp/test_aircon_controller.cpp): `testAirconTimestepSearchInventory` |
| 温度優先 DUCT_CENTRAL の逆モード吹出は対象機 OFF で同じ時刻を 1 回再試行する | [仕様 第十一章 §2.5](../../docs/specification/11_equipment.md#25-逆モード吹出の時間段階再試行)、[空調制御 §4.5](aircon_control.md#45-逆モード吹出の-off-再試行) | [aircon_airflow.cpp](../solver/aircon/aircon_airflow.cpp): `oppositeModeOutletAircon`、[simulation_runner.cpp](../solver/simulation_runner.cpp): `TimestepAttemptStart` | [test_aircon_airflow.cpp](../solver/tests_cpp/test_aircon_airflow.cpp): `testOppositeModeOutletAircon`（検出の境界）。[test_simulation_runner_integration.cpp](../solver/tests_cpp/test_simulation_runner_integration.cpp): フックによる OFF 再試行の復元・1回制限・冷暖房。記録は `timestep_retry_diagnostics` と `off_outlet_retry_accepted` |
| 同時求解の候補は全体の収支検査に合格した場合だけ採用し、それ以外は逐次法へ戻る | [仕様 第六章 §4.4](../../docs/specification/06_coupling.md#44-圧力温度湿度の同時求解) | [coupled_solver_policy.cpp](../solver/core/coupled_solver_policy.cpp): `selectedMode`、[coupled_solver.cpp](../solver/core/coupled_solver.cpp): `tryPrediction`、[simulation_timestep_state.cpp](../solver/simulation_timestep_state.cpp): `selectAutomaticTrial` | [test_coupled_solver.cpp](../solver/tests_cpp/test_coupled_solver.cpp)。[test_dry_coupling_default.py](../tests_py/physics/test_dry_coupling_default.py)、[test_reduced_ptx_duct.py](../tests_py/physics/test_reduced_ptx_duct.py)、[test_reduced_ptx_multi_duct.py](../tests_py/physics/test_reduced_ptx_multi_duct.py)、[test_ptx_mixed_fleet.py](../tests_py/physics/test_ptx_mixed_fleet.py)、[test_ptx_concentration.py](../tests_py/physics/test_ptx_concentration.py) |
| 暖冷房別設定の AUTO は必要負荷と受理温度による温度境界制御を行い、棄却候補の履歴を確定しない | [仕様 第十一章 §2.6](../../docs/specification/11_equipment.md#26-暖房冷房の設定温度を分ける通年-auto) | [simulation_runner.cpp](../solver/simulation_runner.cpp): `solveIntoScratch` | [test_dual_auto.py](../tests_py/test_dual_auto.py): 運転方向、運転モードを明示した計算との一致、温度境界切替後の解法選択、温度帯内無負荷の1候補受理 |
| 停止・設定維持・能力上限は、顕熱の下限、全熱の上限、未達温度で共通に判定する | [仕様 第十一章 §4.6](../../docs/specification/11_equipment.md#46-停止設定維持能力上限の切替) | [aircon_capacity.h](../solver/aircon/aircon_capacity.h): `dutyState`, `projectDuty`; [aircon_airflow.h](../solver/aircon/aircon_airflow.h): `projectRunningFan` | [test_aircon_mcp_reference.cpp](../solver/tests_cpp/test_aircon_mcp_reference.cpp)、`projectRunningFan` は [test_aircon_controller.cpp](../solver/tests_cpp/test_aircon_controller.cpp) |
| 最短運転・停止時間は確定した時刻だけを数える | [仕様 第十一章 §2.7](../../docs/specification/11_equipment.md#27-最短運転停止時間) | [aircon_onoff.cpp](../solver/aircon/aircon_onoff.cpp): `applyMinOnOffDuration`、[aircon_controller.cpp](../solver/aircon/aircon_controller.cpp): `applyPreset`、`endOnOffDurationTimestep` | [test_aircon_duration.py](../tests_py/test_aircon_duration.py) |
| 外側上限と反復上限のフォールバック | [計算ループ §4–5](simulation_loops.md) | [simulation_runner_helpers.cpp](../solver/simulation_runner_helpers.cpp), [simulation_coupling_control.cpp](../solver/simulation_coupling_control.cpp) | [test_simulation_control_flow.cpp](../solver/tests_cpp/test_simulation_control_flow.cpp): `testEffectiveIterationFallback`, `testOuterMaxIterationsThrow`, `testOuterAcceptDoesNotThrow` |
| 潜熱は湿度・温度・内側湿度連成が有効なときだけ適用する | [計算ループ §5.2](simulation_loops.md) | [common_types.h](../solver/types/common_types.h): `latentCouplingActive`; [sim_constants_parser.cpp](../solver/parser/sim_constants_parser.cpp) | [test_simulation_control_flow.cpp](../solver/tests_cpp/test_simulation_control_flow.cpp): `testLatentCouplingActiveRequiresHumidity`。同ファイルに非連成や温度 OFF と潜熱モードの併用を拒否するパーサ検証あり |
| 非連成湿度の未知ノードは時間積分基準をステップ開始時に固定し、固定境界は更新を保持する | [計算ループ §5.2](simulation_loops.md) | [simulation_inner_coupling.cpp](../solver/simulation_inner_coupling.cpp): `runDecoupledHumidityStep` | 実装を確認済み。この動作を直接検証する専用テストは今回の確認範囲では未確認。変更時は外側反復回数を変えても時間を二重に進めないケースを確認する |

物理的な妥当性の保証範囲は [validation_strategy.md](../../docs/validation_strategy.md)、主要 C++ テストの観点は [cpp_test_catalog.md](cpp_test_catalog.md) を参照してください。関数の分岐テストと、シミュレーション全体の収支・精度の検証は区別します。

## 文書を更新する手順

1. 変更対象の入力条件・期待結果・異常時の動作を、上表の仕様正本に記載する。例や利用ガイドには要点と正本へのリンクを置く。
2. 実装説明と制約を見直す。数値近似やフォールバックでは、目的に加えて失われる性質と適用条件を記載する。
3. 対応するテストの実際の assertion を確認し、変更した仕様を検証できるか判断する。未検証の条件はその旨を記録し、合格済みと扱わない。
4. 影響する既存テストを実行し、必要な場合に境界値・収支・回帰の検証を追加する。文書だけの修正ではコード照合、リンク確認、差分確認を行い、未実行のテストを明記する。
5. コード変更と関連文書を同じ変更単位で管理する。公開互換性の扱いは [public_api.md](../../docs/public_api.md) と [release_policy.md](../../docs/release_policy.md) に従う。

## 今回の確認記録

- 確認日: 2026-09-13。
- 対象: この作業コピーの上表の実装・テスト。push 前に `bbf924b` の main と再照合し、非連成湿度の未知ノード復元と固定境界保持を反映。別バージョンへの適用は再照合が必要。
- 方法: ソースとテストの読解。文書修正に伴う数値テストの実行は行っていない。
- 未確認: 全機能の網羅性、Word 版文書との同期、全テストの合格状況。
- 2026-12-25: 同時求解、通年 AUTO、最短運転・停止時間の3行を追加。`c1de9d2` のソースとテストの読解による。
- 2026-12-26: 停止・設定維持・能力上限の行を追加。`8776278` のソースとテストの読解による。
